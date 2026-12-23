"""Experimental compression of complete, visible 2x2 context groups."""

from dataclasses import dataclass

import torch
from torch import Tensor


def _select(values: Tensor, indices: Tensor) -> Tensor:
    return values.gather(1, indices.unsqueeze(-1).expand(-1, -1, values.shape[-1]))


@dataclass(frozen=True)
class ContextMerge:
    members: Tensor
    singles: Tensor
    inverse: Tensor

    def pool(self, values: Tensor) -> Tensor:
        """Pool features and positions with exactly the same mapping."""
        groups = _select(values, self.members.flatten(1)).unflatten(1, self.members.shape[1:])
        return torch.cat((groups.mean(2), _select(values, self.singles)), dim=1)

    def restore(self, encoded: Tensor, pooled: Tensor, fine: Tensor) -> Tensor:
        """Broadcast encoder updates and keep the local differences within each group."""
        return fine + _select(encoded - pooled, self.inverse)


@torch.no_grad()
def plan_context_merge(visible: Tensor, mask: Tensor, grid: tuple[int, int], ratio: float) -> ContextMerge | None:
    """Rank disjoint visible squares by mean within-square variance across channels."""
    batch, length, _ = visible.shape
    height, width = grid
    budget = int(length * ratio / 3)
    if not budget or min(grid) < 2:
        return None
    # A single dense transformer call needs equal sequence lengths. Ragged masks
    # keep the standard padding behavior and never enter the routing path.
    if not (mask.sum(1) == length).all():
        return None
    indices = torch.arange(height * width, device=mask.device).view(height, width)
    squares = indices.unfold(0, 2, 2).unfold(1, 2, 2).reshape(-1, 4)
    complete = mask[:, squares].all(-1)
    count = min(budget, int(complete.sum(1).min()))
    if not count:
        return None
    # Index the compact visible sequence only. Dummy slots of incomplete groups
    # can only reference visible values and cannot enter the selected set.
    compact = (mask.long().cumsum(1) - 1).clamp_min(0)[:, squares]
    candidates = _select(visible, compact.flatten(1)).unflatten(1, compact.shape[1:])
    scores = candidates.float().var(2, correction=0).mean(-1).nan_to_num(nan=torch.finfo(torch.float32).max)
    order = scores.masked_fill(~complete, torch.inf).argsort(stable=True)[:, :count]
    members = compact.gather(1, order.unsqueeze(-1).expand(-1, -1, 4))
    grouped = torch.zeros((batch, length), device=mask.device, dtype=torch.bool)
    grouped.scatter_(1, members.flatten(1), True)
    positions = torch.arange(length, device=mask.device).expand(batch, -1)
    singles = positions[~grouped].view(batch, length - 4 * count)
    inverse = (~grouped).long().cumsum(1) + count - 1
    group_ids = torch.arange(count, device=mask.device).repeat_interleave(4).expand(batch, -1)
    inverse.scatter_(1, members.flatten(1), group_ids)
    return ContextMerge(members, singles, inverse)
