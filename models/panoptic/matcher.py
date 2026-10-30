"""Hungarian matching of tube queries to GT instances (Mask2Former costs, masks over the tube)."""
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def batch_dice_cost(logits, targets):
    """Dice cost between every query mask [K, N] (logits) and every GT mask [G, N] -> [K, G]."""
    probs = logits.sigmoid()
    numerator = 2 * probs @ targets.T
    denominator = probs.sum(-1)[:, None] + targets.sum(-1)[None, :]
    return 1 - (numerator + 1) / (denominator + 1)


def batch_sigmoid_ce_cost(logits, targets):
    """Mean binary cross-entropy between every query mask [K, N] and every GT mask [G, N] -> [K, G]."""
    pos = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits), reduction='none')
    neg = F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits), reduction='none')
    return (pos @ targets.T + neg @ (1 - targets).T) / logits.shape[1]


@torch.no_grad()
def hungarian_match(cls_logits, mask_logits, gt_classes, gt_masks,
                    class_weight=2.0, mask_weight=5.0, dice_weight=5.0, extra_cost=None):
    """Query index and GT index of each match.

    cls_logits [K, C+1], mask_logits [K, N] at shared sample points (all frames of the tube
    concatenated), gt_classes [G] in 0..C-1, gt_masks [G, N] in {0, 1}; extra_cost [K, G]
    (already weighted) is added, e.g. the centre distance.
    """
    if len(gt_classes) == 0:
        empty = torch.zeros(0, dtype=torch.long, device=cls_logits.device)
        return empty, empty
    cost_class = -cls_logits.float().softmax(-1)[:, gt_classes]
    logits, targets = mask_logits.float(), gt_masks.float()
    cost = (class_weight * cost_class + mask_weight * batch_sigmoid_ce_cost(logits, targets)
            + dice_weight * batch_dice_cost(logits, targets))
    if extra_cost is not None:
        cost = cost + extra_cost.float()
    q, g = linear_sum_assignment(torch.nan_to_num(cost, nan=1e6).cpu().numpy())
    return torch.as_tensor(q, device=cls_logits.device), torch.as_tensor(g, device=cls_logits.device)
