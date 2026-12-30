"""Rooms for an AI to play in while we look at it.

The test rooms and the gym that plays them live in the game repo (tools/levels and tools/room_gym),
because they run the game's own code. This borrows them, so the numbers here and there mean the same.
"""

from __future__ import annotations

import os
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .blocks import Block, split
from .brains import Brain
from .measures import Change

GAME_REPO = Path(os.environ.get("DRAGON_JUMP_REPO", Path(__file__).resolve().parents[4] / "dragon-jump-remaster"))
# 300 hand-made and hard test rooms, 800 random ones and 400 winding caves. About 50 caves are impossible.
TEST_ROOMS = ("flat", "hard", "fresh", "caves")
WORLDS = 32
LEVEL_SECONDS = 60
# What the dragon can be doing while it decides.
DOING = ("on the ground", "going up", "coming down")
# A room without medals counts as one with a gold time of 6.25 s in the game.
MADE_UP_GOLD = 6.25
FIRST_LOOK, SECOND_LOOK = 4, 8


@dataclass(frozen=True)
class Look:
    """What one dragon saw at one moment, and what it answered."""

    tick: int
    x: float
    y: float
    facing: int
    state: torch.Tensor
    inputs: torch.Tensor
    press: bool


@cache
def game_tools() -> SimpleNamespace:
    """The game repo's own tools for rooms, as modules."""
    folders = [GAME_REPO / "tools" / name for name in ("room_gym", "levels")]
    if not all(folder.is_dir() for folder in folders):
        raise SystemExit(f"ERROR: the room gym is in the game repo, and {GAME_REPO} is not it. "
                         "Set DRAGON_JUMP_REPO to where it is.")
    kept = sys.path[:]
    sys.path[:0] = map(str, folders)
    try:
        import ai_party_probes
        import ai_room_test
        import gym
        import inputs
        import train
    finally:
        sys.path[:] = kept
    return SimpleNamespace(probes=ai_party_probes, room_test=ai_room_test, gym=gym, inputs=inputs, train=train)


@cache
def blocks_of(brain: Brain) -> list[Block]:
    """The brain's list of inputs, in blocks. The room gym says how wide each one is."""
    tools = game_tools()
    room = tools.room_test.read_rooms("flat")[0].grid
    maps = tools.inputs.Maps([room], "cpu")
    values = tools.gym.PLAYER_VALUES + tools.gym.OBJECT_VALUES + tools.gym.LEAN_VALUES + 1

    def width_of(entry: str) -> int:
        eyes = tools.inputs.Eyes(maps, [entry])
        if not hasattr(eyes, "_" + entry.split()[0]):
            return 0
        return eyes(torch.zeros((1, values)), torch.zeros(1, dtype=torch.long)).shape[1]

    blocks = split(brain.recipe, width_of)
    found = sum(len(block.columns) for block in blocks)
    if found != brain.inputs:
        raise SystemExit(f"ERROR: {brain.name} reads {brain.inputs} inputs, but its list makes {found} now. "
                         "The room gym's inputs.py has changed since it was trained.")
    return blocks


class Rooms:
    """Copies of the game that play many rooms at once. Use it in a `with`, which closes them."""

    def __init__(self, brains: Sequence[Brain], rooms: Sequence[str] = TEST_ROOMS, level: str | None = None,
                 games: int | None = None) -> None:
        """Plays the test rooms, or only one `level` such as 1-4. `brains` are the ones that will play."""
        self.tools = game_tools()
        self.exams = self._level(level) if level else self._tests(rooms)
        self.maps = self.tools.inputs.Maps(self.exams.grids, "cpu")
        # The list of the AI in the game is worked out by the game itself, which takes longer.
        lean = any("today" in brain.recipe for brain in brains)
        buttons = {brain.players_button for brain in brains}
        if len(buttons) > 1:
            raise SystemExit("ERROR: these AIs were trained with different buttons, so look at them one by one.")
        games = 1 if level else games or max(1, min(8, (os.cpu_count() or 4) // 2 + 1))
        self._folder = tempfile.TemporaryDirectory(prefix="plaiground-rooms.")
        folder = Path(self._folder.name)
        codes = "\n".join(map(self.tools.probes.encode, self.exams.grids))
        (folder / "rooms.txt").write_text(codes, encoding="utf-8")
        self.tools.gym.prepare_copy(folder / "godot", lean)
        self.gym = self.tools.gym.Gym(folder / "godot", folder / "rooms.txt", games, 1 if level else WORLDS, lean,
                                      gold=MADE_UP_GOLD, players_button=buttons.pop())

    def __enter__(self) -> Rooms:
        return self

    def __exit__(self, *_error: object) -> None:
        self.gym.close()
        self._folder.cleanup()

    def __len__(self) -> int:
        return len(self.exams.grids)

    def _tests(self, names: Sequence[str]) -> object:
        exams = self.tools.train.Exams()
        unknown = set(names) - set(exams.sets)
        if unknown:
            raise SystemExit(f"ERROR: no rooms are called {', '.join(unknown)}; there are {', '.join(exams.sets)}")
        chosen = [index for name in names for index in exams.sets[name]]
        return self._only(exams, chosen)

    def _level(self, name: str) -> object:
        exams = self.tools.train.Exams()
        names = [found for found, _grid in self.tools.train.levels()]
        if name not in names:
            raise SystemExit(f"ERROR: no level is called {name}; there are {', '.join(names)}")
        return self._only(exams, [exams.sets["levels"][names.index(name)]])

    @property
    def kinds(self) -> np.ndarray:
        """What kind each room is, such as "platforms" or "climb"."""
        return np.array(self.exams.kinds)

    @staticmethod
    def _only(exams: object, chosen: list[int]) -> object:
        exams.grids = [exams.grids[index] for index in chosen]
        exams.kinds = [exams.kinds[index] for index in chosen]
        exams.limits = exams.limits[chosen]
        exams.sets = {"all": range(len(chosen))}
        return exams

    def doing(self, states: torch.Tensor) -> torch.Tensor:
        """What every dragon is doing, as a place in DOING."""
        in_the_air = torch.where(states[:, self.tools.gym.VY] < 0, 1, 2)
        return torch.where(states[:, self.tools.gym.FLOOR] > 0, 0, in_the_air)

    def play(self, brain: Brain, change: Change | None = None, when: str | None = None,
             watch: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None] | None = None) -> np.ndarray:
        """Plays every room once and tells which ones it cleared. `change` may alter what the AI sees,
        and `when` is one of DOING: then only the dragons that are doing that are changed.
        `watch` gets every look: the states of all dragons, what they saw, and their answers."""
        seen: dict[str, torch.Tensor] = {}
        base = self.tools.inputs.Eyes

        def altered(inputs: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
            if change is None or when is None:
                return inputs if change is None else change(inputs)
            chosen, inputs = self.doing(states) == DOING.index(when), inputs.clone()
            inputs[chosen] = change(inputs[chosen])
            return inputs

        class Watched(base):
            def __call__(self, states: torch.Tensor, rooms: torch.Tensor) -> torch.Tensor:
                seen["states"], seen["inputs"] = states, altered(super().__call__(states, rooms), states)
                return seen["inputs"]

        late = torch.zeros((self.gym.size, 2))

        def answer(inputs: torch.Tensor) -> torch.Tensor:
            answers = brain.network(inputs)
            if brain.from_the_game:
                answers = self._start_late(answers, seen["states"], late)
            if watch is not None:
                watch(seen["states"], inputs, answers)
            return answers

        patience = float("inf") if brain.from_the_game else self.tools.train.PATIENCE
        self.exams.take(self.gym, Watched(self.maps, list(brain.recipe)), answer, 0, patience)
        return self.exams.cleared.astype(bool)

    def _start_late(self, answers: torch.Tensor, states: torch.Tensor, first: torch.Tensor) -> torch.Tensor:
        """The AI in the game waits at first, and acts on its first look one look later."""
        gym = self.tools.gym
        tick = states[:, gym.TICK]
        waits = (states[:, gym.END] == gym.STARTING) | (tick == FIRST_LOOK)
        answers = torch.where((tick == SECOND_LOOK)[:, None], first, answers)
        first[tick == FIRST_LOOK] = answers[tick == FIRST_LOOK]
        return torch.where(waits[:, None], answers.new_tensor([1.0, 0.0]), answers)

    def time_spent(self, brain: Brain) -> tuple[np.ndarray, np.ndarray]:
        """Plays every room once: which ones it cleared, and how much of its time goes to each of DOING."""
        looks = np.zeros(len(DOING))

        def watch(states: torch.Tensor, _inputs: torch.Tensor, _answers: torch.Tensor) -> None:
            playing = states[states[:, self.tools.gym.END] == 0]
            looks[:] += np.bincount(self.doing(playing).numpy(), minlength=len(DOING))

        cleared = self.play(brain, watch=watch)
        return cleared, looks / looks.sum()

    def moments(self, brain: Brain, share: float = 0.12) -> torch.Tensor:
        """A sample of what the AI saw while it played all the rooms."""
        dice, kept = torch.Generator().manual_seed(3), []

        def watch(_states: torch.Tensor, inputs: torch.Tensor, _answers: torch.Tensor) -> None:
            kept.append(inputs[torch.rand(len(inputs), generator=dice) < share].clone())

        self.play(brain, watch=watch)
        return torch.cat(kept)

    def follow(self, brain: Brain) -> list[Look]:
        """Everything one dragon saw on the level this was opened for, look by look."""
        gym, looks = self.tools.gym, []

        def watch(states: torch.Tensor, inputs: torch.Tensor, answers: torch.Tensor) -> None:
            state = states[0]
            if state[gym.END] == 0 and state[gym.TICK] > 0:
                looks.append(Look(int(state[gym.TICK]), float(state[gym.X]), float(state[gym.Y]),
                                  int(state[gym.FACING]), state.clone(), inputs[0].clone(),
                                  bool(answers[0, 1] > answers[0, 0])))

        self.play(brain, watch=watch)
        return looks

    def seen_by(self, brain: Brain, look: Look) -> torch.Tensor:
        """What another AI would see at that same moment."""
        eyes = self.tools.inputs.Eyes(self.maps, list(brain.recipe))
        return eyes(look.state[None], torch.zeros(1, dtype=torch.long))[0]
