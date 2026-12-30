"""Looking at an AI: what it sees, what it uses, and what goes on inside.

`tools/inspect_ai.py` is the command for all of it.
"""

from .blocks import PART_NAMES, Block, pick, split
from .brains import Brain, load
from .measures import changes, look_inside, luck, scramble

__all__ = ["PART_NAMES", "Block", "Brain", "changes", "load", "look_inside", "luck", "pick", "scramble", "split"]
