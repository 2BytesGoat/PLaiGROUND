#!/usr/bin/env python3
"""Compare lists of AI inputs on recorded runs, without opening the game.

For each list, small networks learn to press the recorded button. They are then
tested on new runs of levels they trained on, and on a level they never saw:
every level is left out of the training once. Every level counts the same, and
so do the two buttons, so guessing scores 50%.

It shows which inputs can go. It cannot show whether a new input would help,
because the recorded players never had it, and it counts button presses, not
finished levels. ``--passes 6`` is enough to screen (about a minute a list);
use ``--passes 15`` for numbers to quote.

Examples:
    .venv/bin/python tools/compare_inputs.py
    .venv/bin/python tools/compare_inputs.py --passes 15 \
      --only "today's list" "short list" "nothing of the level"
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from plaiground.observations import spec

DATA = Path("runs/distill_campaign_student/dataset_verified_false_ddqn")
RUN_KEYS = ("route_index", "episode", "episode_index", "route", "route_signature")
SPEED_X, SPEED_Y, FACING, STATE, JUMP_PHASE = range(
    spec.LEAN_PLAYER_OFFSET, spec.LEAN_PLAYER_OFFSET + 5
)
POWERUPS = slice(JUMP_PHASE + 1, JUMP_PHASE + 4)
CLOCK = JUMP_PHASE + 4
RAYS = slice(spec.LEAN_COLLISION_OFFSET, spec.LEAN_FLOW_OFFSET)
PATH = slice(spec.LEAN_FLOW_OFFSET, spec.LEAN_OBSERVATION_SIZE)
HOLD_FLAGS = slice(spec.LEAN_OBSERVATION_SIZE, spec.LEAN_STICK_OBSERVATION_SIZE)
TILE_IDS, POWERUP_IDS, STATES = 15, 5, 13
# Tile ID -> what it does: nothing, solid, deadly, exit, bounce, pick-up, dissolve.
TILE_KINDS = np.array([0, 1, 0, 2, 3, 1, 4, 5, 1, 6, 5, 5, 5, 5, 0])
# spec.RAW_DIRECTION_NAMES as seen in a mirror: E and W swap, S and N stay.
MIRRORED = [4, 3, 2, 1, 0, 7, 6, 5]


def one_hot(values: np.ndarray, size: int) -> np.ndarray:
    return np.eye(size, dtype=np.float32)[values.astype(int)].reshape(len(values), -1)


def mirror(rows: np.ndarray) -> np.ndarray:
    """Flips the view of every row that faces left, so ahead is always right."""
    result = rows.copy()
    left = rows[:, FACING] < 0
    part = rows[left]
    for start in (spec.LEAN_TILE_ID_OFFSET, spec.LEAN_ROTATION_OFFSET, spec.LEAN_PHASE_OFFSET):
        grid = part[:, start : start + spec.GRID_CELLS].reshape(-1, spec.GRID_SIZE, spec.GRID_SIZE)
        part[:, start : start + spec.GRID_CELLS] = grid[:, :, ::-1].reshape(-1, spec.GRID_CELLS)
    part[:, SPEED_X] *= -1
    part[:, FACING] = 1
    rays = part[:, RAYS].reshape(-1, spec.RAW_DIRECTIONS, spec.RAW_COLLISION_FLOATS)
    part[:, RAYS] = rays[:, MIRRORED].reshape(len(part), -1)
    part[:, PATH] = part[:, PATH][:, MIRRORED]
    result[left] = part
    return result


def features(
    rows: np.ndarray,
    tiles: str = "every kind",
    rotation_and_phase: bool = True,
    clock: bool = True,
    rays: bool = True,
    path: bool = True,
    hold_flags: bool = True,
    powerups: bool = True,
    every_state: bool = True,
    facing: bool = True,
) -> np.ndarray:
    parts = [rows[:, [SPEED_X, SPEED_Y, JUMP_PHASE]]]
    grid = rows[:, : spec.GRID_CELLS].astype(int)
    if tiles == "every kind":
        parts.append(one_hot(grid, TILE_IDS))
    elif tiles == "grouped":
        kinds = one_hot(TILE_KINDS[grid], TILE_KINDS.max() + 1)
        parts.append(kinds.reshape(len(rows), spec.GRID_CELLS, -1)[:, :, 1:].reshape(len(rows), -1))
    if rotation_and_phase:
        parts.append(rows[:, spec.LEAN_ROTATION_OFFSET : spec.LEAN_PLAYER_OFFSET])
    if facing:
        parts.append(rows[:, [FACING]])
    if clock:
        parts.append(rows[:, [CLOCK]])
    if every_state:
        parts.append(one_hot(np.clip(rows[:, STATE], 0, STATES - 1), STATES))
    else:
        walled = spec.PLAYER_STATE_NAMES.index("Walled")
        grounded = np.isin(rows[:, STATE], (0, 1))
        parts.append(np.stack([grounded, rows[:, STATE] == walled], axis=1))
    if powerups:
        parts.append(one_hot(rows[:, POWERUPS] + 1, POWERUP_IDS))
    if rays:
        hits = rows[:, RAYS].reshape(len(rows), spec.RAW_DIRECTIONS, spec.RAW_COLLISION_FLOATS)
        parts += [hits[:, :, :2].reshape(len(rows), -1), one_hot(hits[:, :, 2], spec.TYPE_BITS)]
    if path:
        parts.append(rows[:, PATH])
    if hold_flags:
        parts.append(rows[:, HOLD_FLAGS])
    return np.concatenate(parts, axis=1).astype(np.float32)


SHORT = dict(tiles="grouped", rotation_and_phase=False, clock=False, powerups=False,
             every_state=False, facing=False)
LISTS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "today's list": features,
    "no clock": lambda rows: features(rows, clock=False),
    "no rotation or phase": lambda rows: features(rows, rotation_and_phase=False),
    "no rays": lambda rows: features(rows, rays=False),
    "no path": lambda rows: features(rows, path=False),
    "no hold or ceiling flags": lambda rows: features(rows, hold_flags=False),
    "tiles grouped by what they do": lambda rows: features(rows, tiles="grouped"),
    "always facing right": lambda rows: features(mirror(rows), facing=False),
    "short list, with rays": lambda rows: features(mirror(rows), **SHORT),
    "short list": lambda rows: features(mirror(rows), rays=False, **SHORT),
    "nothing of the level": lambda rows: features(
        rows, tiles="none", rotation_and_phase=False, clock=False, rays=False, path=False,
        powerups=False, every_state=False),
}


def load(folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rows, pressed buttons, levels and run ids of the runs that finished."""
    rows, buttons, levels, runs = [], [], [], []
    for number, entry in enumerate(json.loads((folder / "index.json").read_text(encoding="utf-8"))):
        source = Path(entry if isinstance(entry, str) else entry["path"])
        with np.load(source / "transitions.npz") as data:
            good = data["route_success"]
            run_key = next(key for key in RUN_KEYS if key in data.files)
            rows.append(data["obs_raw"][good])
            buttons.append(data["actions"][good])
            levels.append(data["level"].astype(str)[good])
            runs.append(np.array([f"{number}-{run}" for run in data[run_key][good]]))
    return tuple(np.concatenate(part) for part in (rows, buttons, levels, runs))


def predict(inputs: np.ndarray, buttons: np.ndarray, weights: np.ndarray, train: np.ndarray,
            test: np.ndarray, seed: int, passes: int) -> np.ndarray:
    torch.manual_seed(seed)
    network = torch.nn.Sequential(
        torch.nn.Linear(inputs.shape[1], 128), torch.nn.ReLU(),
        torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, 2))
    optimizer = torch.optim.Adam(network.parameters(), 1e-3)
    order = torch.Generator().manual_seed(seed)
    x, y, w = (torch.tensor(part[train]) for part in (inputs, buttons, weights))
    for _ in range(passes):
        shuffled = torch.randperm(len(x), generator=order)
        for start in range(0, len(x), 256):
            batch = shuffled[start : start + 256]
            losses = torch.nn.functional.cross_entropy(network(x[batch]), y[batch], reduction="none")
            optimizer.zero_grad()
            (losses * w[batch]).mean().backward()
            optimizer.step()
    with torch.no_grad():
        return network(torch.tensor(inputs[test])).argmax(1).numpy()


def balanced(predicted: np.ndarray, pressed: np.ndarray) -> float:
    return float(np.mean([(predicted[pressed == b] == b).mean() for b in (0, 1) if (pressed == b).any()]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare lists of AI inputs on recorded runs.")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--only", nargs="+", choices=list(LISTS), default=list(LISTS), metavar="LIST",
                        help="; ".join(LISTS))
    parser.add_argument("--passes", type=int, default=6, help="passes over the recordings (default 6)")
    args = parser.parse_args()

    rows, buttons, levels, runs = load(args.data)
    names = sorted(set(levels), key=lambda level: int(level.split("-")[1]))
    share = {level: 1.0 / (levels == level).sum() for level in names}
    weights = np.array([share[level] for level in levels], dtype=np.float32)
    weights /= weights.mean()
    with_runs = [level for level in names if len(set(runs[levels == level])) >= 6]
    left_out = [level for level in names if (levels == level).sum() >= 80]
    print(f"{len(rows)} moments, {len(set(runs))} runs, {args.passes} passes")
    print(f"known levels: {len(with_runs)} with at least 6 runs, 5 splits | "
          f"a new level: {len(left_out)} left out in turn, 3 tries")
    print(f"{'':<32}{'inputs':>7}{'known levels':>14}{'a new level':>13}")
    for name in args.only:
        inputs = LISTS[name](rows)
        known = []
        for split in range(5):
            chooser = np.random.default_rng(10 + split)
            held = np.zeros(len(rows), dtype=bool)
            for level in with_runs:
                here = np.array(sorted(set(runs[levels == level])))
                held |= np.isin(runs, chooser.choice(here, max(1, len(here) // 5), replace=False))
            guess = predict(inputs, buttons, weights, ~held, held, split, args.passes)
            known.append(np.mean([balanced(guess[levels[held] == level], buttons[held][levels[held] == level])
                                  for level in with_runs]))
        new = [balanced(predict(inputs, buttons, weights, levels != level, levels == level, seed, args.passes),
                        buttons[levels == level]) for level in left_out for seed in range(3)]
        print(f"{name:<32}{inputs.shape[1]:>7}{np.mean(known):>14.1%}{np.mean(new):>13.1%}", flush=True)


if __name__ == "__main__":
    main()
