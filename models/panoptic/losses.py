"""Mask losses on sampled points (Mask2Former), over the whole tube of forecast frames."""
import torch
import torch.nn.functional as F


def dice_loss(logits, targets):
    """Dice loss per mask: logits, targets [M, N] -> [M]."""
    probs = logits.sigmoid()
    numerator = 2 * (probs * targets).sum(-1)
    denominator = probs.sum(-1) + targets.sum(-1)
    return 1 - (numerator + 1) / (denominator + 1)


def sigmoid_ce_loss(logits, targets):
    """Binary cross-entropy per mask, averaged over its points: [M, N] -> [M]."""
    return F.binary_cross_entropy_with_logits(logits, targets, reduction='none').mean(-1)


def sample_valid(valid, num, generator=None):
    """`num` indices drawn uniformly, with replacement, from the True entries of valid [N].
    Returns None when nothing is valid."""
    idx = valid.nonzero().squeeze(1)
    if len(idx) == 0:
        return None
    return idx[torch.randint(len(idx), (num,), device=valid.device, generator=generator)]


def importance_indices(cand_logits, num_points, importance_ratio=0.75):
    """Per mask, the most uncertain candidates (|logit| smallest) plus random ones.

    cand_logits [M, T, n_cand] -> indices [M, T, num_points] into the candidate axis.
    """
    M, T, n_cand = cand_logits.shape
    n_imp = int(importance_ratio * num_points)
    with torch.no_grad():
        top = (-cand_logits.abs()).topk(n_imp, dim=-1).indices
    rand = torch.randint(n_cand, (M, T, num_points - n_imp), device=cand_logits.device)
    return torch.cat([top, rand], dim=-1)
