"""Which inputs belong together.

An AI reads one long list of numbers. The list is made of blocks, such as "rays 16 12", and a
block is made of parts: one feeler, one square, one column of the ground. Here both are only sets
of columns, so everything that works with them also works for a block this file has never heard of:
each of its inputs is then a part of its own.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

# What a person would call each block. A block that is missing here goes by its own name.
PLAIN_NAMES = {
    "view": "the squares around it",
    "kinds": "the squares around it",
    "rays": "the feelers",
    "ground": "the ground and ceiling ahead",
    "push": "which way the pads push",
    "path": "the next step to the exit",
    "far": "the path further on",
    "body": "speed, contact, jump and cards",
    "airjump": "the free jump in the air",
    "inside": "where in its square it is",
    "clock": "the medal clock",
    "stuck": "how long it has been stuck",
    "turns": "rotation and timing of the squares",
    "motion": "speed, facing and jump",
    "state": "what it is doing",
    "cards": "the cards it holds",
    "flags": "ceiling, holding and sticking",
}
# And the parts of the blocks that have a place around the dragon.
PART_NAMES = {"view": "squares", "kinds": "squares", "push": "squares", "rays": "feelers", "ground": "columns"}
# The 957 inputs of the AI in the game, in order (feature_layout in its .json): the widths of its blocks.
TODAY = (("view", 735), ("turns", 98), ("motion", 4), ("clock", 1), ("state", 13), ("cards", 15),
         ("rays", 80), ("path", 8), ("flags", 3))
TODAY_CELLS, TODAY_RAYS = 49, 8


@dataclass(frozen=True)
class Block:
    """`numbers` are its settings, such as (16, 12) for 16 feelers that reach 12 squares."""

    name: str
    numbers: tuple[int, ...]
    columns: tuple[int, ...]
    parts: tuple[tuple[int, ...], ...]

    @property
    def plain_name(self) -> str:
        return PLAIN_NAMES.get(self.name, self.name)


def split(recipe: Sequence[str], width_of: Callable[[str], int]) -> list[Block]:
    """The blocks of a list of inputs. `width_of` tells how many inputs an entry of the recipe makes."""
    blocks, start = [], 0
    for entry in recipe:
        if entry == "today":
            for name, width in TODAY:
                blocks.append(_block(name, (), start, width, today=True))
                start += width
            continue
        name, *numbers = entry.split()
        width = width_of(entry)
        if width:
            blocks.append(_block(name, tuple(map(int, numbers)), start, width))
            start += width
    return blocks


def _block(name: str, numbers: tuple[int, ...], start: int, width: int, today: bool = False) -> Block:
    columns = tuple(range(start, start + width))
    if today and name == "view":
        parts = _runs(columns, width // TODAY_CELLS)
    elif today and name == "rays":
        # First how near and whether it hit, for every feeler, and then eight switches for what it hit.
        numeric, kinds = columns[:2 * TODAY_RAYS], columns[2 * TODAY_RAYS:]
        parts = tuple(near + kind for near, kind in zip(_runs(numeric, 2), _runs(kinds, 8)))
    elif name == "rays":
        parts = _runs(columns, 3)
    elif name in ("view", "kinds", "push"):
        behind, front, up, down = numbers
        parts = _runs(columns, width // ((behind + front + 1) * (up + down + 1)))
    elif name == "ground":
        # Five rows, one after the other, of one value for each column ahead.
        ahead = numbers[0] + 1
        parts = tuple(columns[column::ahead] for column in range(ahead))
    else:
        parts = _runs(columns, 1)
    return Block(name, numbers, columns, parts)


def _runs(columns: tuple[int, ...], length: int) -> tuple[tuple[int, ...], ...]:
    return tuple(columns[at:at + length] for at in range(0, len(columns), length))


def pick(blocks: Sequence[Block], text: str) -> tuple[str, list[int]]:
    """Reads a group such as "underneath=rays:2-6,8": its name and its columns.

    Parts count from 0. Feelers start straight ahead and turn down, squares go row by row from the
    top, and columns of the ground start under the dragon. Several blocks are joined with a +.
    """
    name, _, places = text.rpartition("=")
    columns: list[int] = []
    for place in places.split("+"):
        block_name, _, numbers = place.partition(":")
        block = next((block for block in blocks if block.name == block_name), None)
        if block is None:
            raise ValueError(f"no block is called {block_name!r}; it has {', '.join(b.name for b in blocks)}")
        if not numbers:
            columns += block.columns
            continue
        for piece in numbers.split(","):
            first, _, last = piece.partition("-")
            chosen = range(int(first), int(last or first) + 1)
            if not chosen or chosen[-1] >= len(block.parts):
                raise ValueError(f"{block_name} has parts 0 to {len(block.parts) - 1}, not {piece}")
            columns += [column for part in chosen for column in block.parts[part]]
    return name or places, columns
