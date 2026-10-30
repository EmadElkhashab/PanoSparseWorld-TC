import os
import utils
import logging
import argparse
import importlib
import numpy as np
import torch
import torch.distributed
import torch.distributed as dist
import torch.backends.cudnn as cudnn
from mmcv import Config
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmcv.runner import load_checkpoint
from mmdet.apis import set_random_seed, multi_gpu_test, single_gpu_test
from mmdet3d.datasets import build_dataset, build_dataloader
from mmdet3d.models import build_model
from models.utils import VERSION


def save_predictions(dataset, results, num_frames, out_dir):
    """One <token>.npz per sample in the --pred-dir format of tools/panoptic/eval_panoptic.py."""
    os.makedirs(out_dir, exist_ok=True)
    for i, info in enumerate(dataset.data_infos):
        arrays = {}
        for k in range(num_frames):
            r = results[i * num_frames + k]
            arrays['occ_loc_%d' % k] = r['occ_loc'].astype(np.int16)
            arrays['sem_pred_%d' % k] = r['sem_pred'].astype(np.uint8)
            if 'inst_pred' in r:
                arrays['inst_pred_%d' % k] = r['inst_pred'].astype(np.uint16)
        scores = results[i * num_frames].get('inst_scores')
        if scores:
            arrays['score_ids'] = np.array(list(scores.keys()), dtype=np.int64)
            arrays['score_vals'] = np.array(list(scores.values()), dtype=np.float32)
        np.savez_compressed(os.path.join(out_dir, info['token'] + '.npz'), **arrays)
    logging.info('Saved %d predictions to %s' % (len(dataset.data_infos), out_dir))


def evaluate(dataset, results, fut_index, epoch):
    metrics = dataset.evaluate(results, fut_index, jsonfile_prefix='submission')
    return metrics

    # mAP = metrics['pts_bbox_NuScenes/mAP']
    # mATE = metrics['pts_bbox_NuScenes/mATE']
    # mASE = metrics['pts_bbox_NuScenes/mASE']
    # mAOE = metrics['pts_bbox_NuScenes/mAOE']
    # mAVE = metrics['pts_bbox_NuScenes/mAVE']
    # mAAE = metrics['pts_bbox_NuScenes/mAAE']
    # NDS = metrics['pts_bbox_NuScenes/NDS']

    # logging.info('--- Evaluation Results (Epoch %d) ---' % epoch)
    # logging.info('mAP: %.4f' % metrics['pts_bbox_NuScenes/mAP'])
    # logging.info('mATE: %.4f' % metrics['pts_bbox_NuScenes/mATE'])
    # logging.info('mASE: %.4f' % metrics['pts_bbox_NuScenes/mASE'])
    # logging.info('mAOE: %.4f' % metrics['pts_bbox_NuScenes/mAOE'])
    # logging.info('mAVE: %.4f' % metrics['pts_bbox_NuScenes/mAVE'])
    # logging.info('mAAE: %.4f' % metrics['pts_bbox_NuScenes/mAAE'])
    # logging.info('NDS: %.4f' % metrics['pts_bbox_NuScenes/NDS'])

    # return {
    #     'mAP': mAP,
    #     'mATE': mATE,
    #     'mASE': mASE,
    #     'mAOE': mAOE,
    #     'mAVE': mAVE,
    #     'mAAE': mAAE,
    #     'NDS': NDS,
    # }


def main():
    parser = argparse.ArgumentParser(description='Validate a detector')
    parser.add_argument('--config', required=True)
    parser.add_argument('--weights', required=True)
    parser.add_argument('--local_rank', type=int, default=0)
    parser.add_argument('--world_size', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--panoptic', action='store_true',
                        help='also report PQ/VPQ/AP against data/nuscenes/occ3d_panoptic_tc')
    parser.add_argument('--save-preds', default=None,
                        help='write one <token>.npz per sample here (eval_panoptic.py --pred-dir format)')
    args = parser.parse_args()

    # parse configs
    cfgs = Config.fromfile(args.config)

    # register custom module
    importlib.import_module('models')
    importlib.import_module('loaders')

    # MMCV, please shut up
    from mmcv.utils.logging import logger_initialized
    logger_initialized['root'] = logging.Logger(__name__, logging.WARNING)
    logger_initialized['mmcv'] = logging.Logger(__name__, logging.WARNING)

    # you need GPUs
    assert torch.cuda.is_available()

    # determine local_rank and world_size
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    
    if 'WORLD_SIZE' not in os.environ:
        os.environ['WORLD_SIZE'] = str(args.world_size)

    local_rank = int(os.environ['LOCAL_RANK'])
    world_size = int(os.environ['WORLD_SIZE'])

    if local_rank == 0:
        utils.init_logging(None, cfgs.debug)
    else:
        logging.root.disabled = True

    logging.info('Using GPU: %s' % torch.cuda.get_device_name(local_rank))
    torch.cuda.set_device(local_rank)

    if world_size > 1:
        logging.info('Initializing DDP with %d GPUs...' % world_size)
        dist.init_process_group('nccl', init_method='env://')

    logging.info('Setting random seed: 0')
    set_random_seed(0, deterministic=True)
    cudnn.benchmark = True

    logging.info('Loading validation set from %s' % cfgs.data.val.data_root)
    val_dataset = build_dataset(cfgs.data.val)
    val_loader = build_dataloader(
        val_dataset,
        samples_per_gpu=args.batch_size,
        workers_per_gpu=cfgs.data.workers_per_gpu,
        num_gpus=world_size,
        dist=world_size > 1,
        shuffle=False,
        seed=0,
    )

    logging.info('Creating model: %s' % cfgs.model.type)
    model = build_model(cfgs.model)
    model.cuda()
    model.fp16_enabled = True

    if world_size > 1:
        model = MMDistributedDataParallel(model, [local_rank], broadcast_buffers=False)
    else:
        model = MMDataParallel(model, [0])

    logging.info('Loading checkpoint from %s' % args.weights)
    checkpoint = load_checkpoint(
        model, args.weights, map_location='cuda', strict=True,
        logger=logging.Logger(__name__, logging.ERROR)
    )

    if 'version' in checkpoint:
        VERSION.name = checkpoint['version']

    if world_size > 1:
        results = multi_gpu_test(model, val_loader, gpu_collect=False)
    else:
        results = single_gpu_test(model, val_loader)

    if local_rank == 0:
        i = 0
        for fut_index in cfgs.future_frames:
            evaluate(val_dataset, results[i::len(cfgs.future_frames)], fut_index, -1)
            i = i + 1
        if args.save_preds:
            save_predictions(val_dataset, results, len(cfgs.future_frames), args.save_preds)
        if args.panoptic:
            val_dataset.eval_panoptic(results)


if __name__ == '__main__':
    main()
