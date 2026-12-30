"""Two ways to tell which inputs an AI uses.

`look_inside` follows its connections, and `changes` tells how often its answer hangs on some inputs.
Both take seconds and count every moment the same, so they miss what is rarely used but decisive.
`scramble` spoils inputs while the AI plays, and the rooms it loses are the answer. None of them tells
whether it could learn to do without. Only training one without those inputs does.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import comb

import numpy as np
import torch
from torch import nn

Change = Callable[[torch.Tensor], torch.Tensor]


def scramble(columns: Sequence[int], seed: int = 5) -> Change:
    """Gives every dragon these inputs from another dragon, so they look real but mean nothing."""
    columns, dice = list(columns), torch.Generator().manual_seed(seed)

    def change(inputs: torch.Tensor) -> torch.Tensor:
        others = torch.randperm(len(inputs), generator=dice).to(inputs.device)
        inputs = inputs.clone()
        inputs[:, columns] = inputs[others][:, columns]
        return inputs

    return change


def look_inside(network: nn.Sequential, moments: torch.Tensor) -> np.ndarray:
    """How much the answer moves with each input, as shares of the whole.

    `moments` are lists of inputs from real play. An input that never changes counts as unused."""
    moments = moments.detach().clone().requires_grad_(True)
    answers = network(moments)
    (answers[:, 1] - answers[:, 0]).sum().backward()
    pull = moments.grad.abs().mean(0) * moments.detach().std(0)
    return pull.div(pull.sum().clamp(min=1e-12)).cpu().numpy()


def changes(network: nn.Sequential, moments: torch.Tensor, columns: Sequence[int]) -> float:
    """In what share of the moments the AI answers something else when these inputs are scrambled."""
    with torch.no_grad():
        before, after = network(moments).argmax(1), network(scramble(columns)(moments)).argmax(1)
    return float((before != after).float().mean())


def luck(lost: int, won: int) -> float:
    """How often a coin would split the rooms that changed at least this unevenly. Above 5% it says nothing."""
    changed = lost + won
    tail = sum(comb(changed, count) for count in range(max(lost, won), changed + 1))
    return min(1.0, 2 * tail / 2**changed)
