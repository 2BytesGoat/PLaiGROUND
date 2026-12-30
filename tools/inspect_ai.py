#!/usr/bin/env python3
"""Look at an AI: which inputs it uses, what goes on inside, and what it sees.

It works for every AI trained in the game's room gym, whatever its list of inputs, and for the AI
in the game (its .json). The game repo has to be next to this one, or in DRAGON_JUMP_REPO.

    uses      plays 1,500 rooms with some inputs scrambled, and tells how many rooms that costs, also
              for each kind of room and, with --when, for what it is doing: some inputs only matter
              when it climbs, or while it is still going up
    inside    follows the connections: seconds instead of minutes, for a first look and a map. It counts
              every moment the same, so it misses what is rarely used but decisive
    sees      draws a moment, or a whole run, from the numbers the AI gets, next to the real game

"uses" does not tell whether an AI could learn to do without those inputs. For that, train one
without them (tools/room_gym/train.py in the game repo) and compare.

Examples:
    .venv/bin/python tools/inspect_ai.py uses runs/room_gym/knows-the-levels
    .venv/bin/python tools/inspect_ai.py uses runs/room_gym/*/ --only rays --group "underneath=rays:2-6"
    .venv/bin/python tools/inspect_ai.py uses runs/room_gym/knows-the-levels --only rays --parts rays --when \\
      --picture feelers.png
    .venv/bin/python tools/inspect_ai.py inside runs/room_gym/knows-the-levels --picture inside.png
    .venv/bin/python tools/inspect_ai.py sees "the new AI=runs/room_gym/knows-the-levels" --level 1-4 --tick 188 \\
      --also "the AI in the game=../dragon-jump-remaster/godot/src/resources/ai/student_lean_stick_512.json" --out pit.png
    .venv/bin/python tools/inspect_ai.py sees runs/room_gym/knows-the-levels --level 1-4 --out run.webp
"""

from __future__ import annotations

import argparse
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from plaiground.inspection import PART_NAMES, Block, Brain, changes, load, look_inside, luck, pick, scramble
from plaiground.inspection import photos as real_game
from plaiground.inspection import pictures
from plaiground.inspection.rooms import DOING, TEST_ROOMS, Look, Rooms, blocks_of

LOOK_TICKS, PHOTO_TICKS = 4, 2
FADE_IN = 22  # the game fades in for this many ticks
MOVING = pictures.Frame(behind=12, ahead=12, up=5.2, down=4.4)
MOVING_SCALE = 32
MAPPED = ("view", "ground", "rays")  # the blocks whose parts have a place around the dragon


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    uses = commands.add_parser("uses", help="scramble inputs while it plays, and count the rooms it loses")
    inside = commands.add_parser("inside", help="read the connections, without scrambling anything")
    for command in (uses, inside):
        command.add_argument("brains", nargs="+", type=named, metavar="BRAIN",
                             help="a brain's folder or the game's .json; NAME=BRAIN gives it another name")
        command.add_argument("--only", nargs="+", metavar="BLOCK", help="only these blocks, such as rays ground")
        command.add_argument("--parts", nargs="+", default=[], metavar="BLOCK",
                             help="every feeler, square or column of these blocks on its own")
        command.add_argument("--group", action="append", default=[], metavar="NAME=BLOCK:FROM-TO",
                             help='your own group, such as "underneath=rays:2-6" or "both=rays+ground"')
        command.add_argument("--rooms", nargs="+", default=list(TEST_ROOMS), metavar="SET",
                             help=f"which rooms (default {' '.join(TEST_ROOMS)}; also levels, flipped, pads)")
        command.add_argument("--games", type=int, help="copies of the game to run (default: by the computer)")
    uses.add_argument("--when", action="store_true",
                      help="also scramble only on the ground, going up or coming down (takes four times as long)")
    uses.add_argument("--picture", type=Path, help="draw the --parts, with the rooms each one costs")
    inside.add_argument("--picture", type=Path, help="draw the map of what it uses, by its connections")

    sees = commands.add_parser("sees", help="draw what it sees at one moment, or all along a run")
    sees.add_argument("brain", type=named, metavar="BRAIN", help="as above, also with a NAME=")
    sees.add_argument("--level", required=True, help="such as 1-4")
    sees.add_argument("--tick", type=int, help="the moment, 60 to a second; without it, the whole run")
    sees.add_argument("--also", type=named, action="append", default=[], metavar="BRAIN",
                      help="what another AI would see at that same moment")
    sees.add_argument("--note", action="append", default=[], metavar="X,Y,COLOUR,WORDS",
                      help="words on the first AI's picture, in squares from the dragon")
    sees.add_argument("--slow", type=float, default=2.0, help="how many times slower the run plays (default 2)")
    sees.add_argument("--out", type=Path, required=True, help=".png for a moment, .webp for a run")

    args = parser.parse_args()
    {"uses": show_uses, "inside": show_inside, "sees": draw_what_it_sees}[args.command](args)


def named(text: str) -> tuple[str, Path]:
    """BRAIN, or NAME=BRAIN to call it something else."""
    name, _, path = text.rpartition("=")
    return name, Path(path)


def opened(brain: tuple[str, Path]) -> Brain:
    name, path = brain
    return replace(load(path), name=name) if name else load(path)


def groups(brain: Brain, blocks: list[Block], args: argparse.Namespace) -> dict[str, list[int]]:
    """The inputs to look at together, by name."""
    known = {block.name for block in blocks}
    unknown = set([*(args.only or []), *args.parts]) - known
    if unknown:
        raise SystemExit(f"ERROR: {brain.name} has no block called {', '.join(unknown)}; it has {', '.join(known)}")
    found = {block.plain_name: list(block.columns) for block in blocks if not args.only or block.name in args.only}
    for block in blocks:
        if block.name in args.parts:
            found |= {_part(block, number): list(part) for number, part in enumerate(block.parts)}
    try:
        return found | dict(pick(blocks, text) for text in args.group)
    except ValueError as error:
        raise SystemExit(f"ERROR: {error}") from error


def show_uses(args: argparse.Namespace) -> None:
    brains = [opened(brain) for brain in args.brains]
    if args.picture and (not set(args.parts) & set(MAPPED) or len({brain.recipe for brain in brains}) > 1):
        raise SystemExit(f"ERROR: a picture needs --parts with one of {', '.join(MAPPED)}, "
                         "and AIs with the same list of inputs")
    cleared: dict[str, dict[str, np.ndarray]] = {}
    while_doing: dict[str, dict[str, dict[str, np.ndarray]]] = {what: {} for what in DOING}
    time_spent = []
    with Rooms(brains, args.rooms, games=args.games) as rooms:
        kinds = rooms.kinds
        print(f"{len(rooms)} rooms, one try each", flush=True)
        for brain in brains:
            untouched, spent = rooms.time_spent(brain)
            time_spent.append(spent)
            mine = cleared[brain.name] = {"": untouched}
            print(f"{brain.name} clears {untouched.mean():.1%}", flush=True)
            for name, columns in groups(brain, blocks_of(brain), args).items():
                mine[name] = rooms.play(brain, scramble(columns))
                for what in DOING if args.when else ():
                    while_doing[what].setdefault(brain.name, {"": untouched})[name] = \
                        rooms.play(brain, scramble(columns), when=what)
        # Neighbours fill in for each other, so what costs nothing alone is also scrambled together.
        everywhere = np.ones(len(kinds), bool)
        quiet = {name: _quiet(cleared, name, everywhere) for name in args.parts}
        for brain in brains:
            for block in blocks_of(brain):
                if len(quiet.get(block.name, ())) > 1:
                    columns = [column for number in quiet[block.name] for column in block.parts[number]]
                    cleared[brain.name][_together(block.name, quiet)] = rooms.play(brain, scramble(columns))
    print("\nPoints lost when these inputs are scrambled (~ could be luck):")
    _losses({brain.name: ({brain.name: cleared[brain.name]}, everywhere) for brain in brains}
            | ({"all of them": (cleared, everywhere)} if len(brains) > 1 else {}))
    print("\nThe same by kind of room" + (", for all of them together:" if len(brains) > 1 else ":"))
    _losses({kind: (cleared, kinds == kind) for kind in dict.fromkeys(kinds)})
    if args.when:
        shares = ", ".join(f"{share:.0%} {what}" for what, share in zip(DOING, np.mean(time_spent, axis=0)))
        print(f"\nThe same, scrambled only while it is doing one thing. Its time: {shares}.")
        _losses({what: (while_doing[what], everywhere) for what in DOING})
    if args.picture:
        blocks = blocks_of(brains[0])
        lost: dict[str, list[float]] = {}
        for block in blocks:
            if block.name in args.parts:
                costs = (_cost(cleared, _part(block, number), everywhere) for number in range(len(block.parts)))
                lost[block.name] = [max(0.0, -change) if chance <= 0.05 else 0.0 for change, chance in costs]
        # The feelers would cover the numbers in the squares.
        apart = [{name: lost[name] for name in names if name in lost} for names in (MAPPED[:2], MAPPED[2:])]
        rows = []
        for some in filter(None, apart):
            totals = [(_together(name, quiet).strip(), _cost(cleared, _together(name, quiet), everywhere)) for name in some]
            notes = ["each one on its own", *(f"{name}: {cost[0]:+.1f}" for name, cost in totals if cost)]
            rows.append(("Rooms lost of every 100", pictures.what_it_misses(blocks, some, real_game.sprite(0), notes)))
        _save(pictures.sheet(rows), args.picture)


def _part(block: Block, number: int) -> str:
    return f"  {block.name} {number}"


def _quiet(cleared: dict[str, dict[str, np.ndarray]], name: str, where: np.ndarray) -> list[int]:
    """The parts of a block that cost nothing on their own, or no more than luck."""
    numbers = {int(row.split()[1]) for rows in cleared.values() for row in rows if row.startswith(f"  {name} ")}
    costs = {number: _cost(cleared, f"  {name} {number}", where) for number in sorted(numbers)}
    return [number for number, (change, chance) in costs.items() if change >= 0 or chance > 0.05]


def _together(name: str, quiet: dict[str, list[int]]) -> str:
    return f"  the {len(quiet[name])} quiet {PART_NAMES.get(name, name)} together"


def _cost(mine: dict[str, dict[str, np.ndarray]], name: str, where: np.ndarray) -> tuple[float, float] | None:
    """How many points these AIs win or lose without `name`, and how often luck alone would do that."""
    both = [(rows[""][where], rows[name][where]) for rows in mine.values() if name in rows]
    if not both:
        return None
    before, after = (np.concatenate(part) for part in zip(*both))
    return (100 * float(after.mean() - before.mean()),
            luck(int((before & ~after).sum()), int((~before & after).sum())))


def _losses(columns: dict[str, tuple[dict[str, dict[str, np.ndarray]], np.ndarray]]) -> None:
    """A table with a row for each group of inputs. A column has the AIs it is about, and the rooms."""
    names = list(dict.fromkeys(name for mine, _where in columns.values() for rows in mine.values() for name in rows if name))
    wide = max(map(len, names)) + 2
    print(" " * wide + "".join(f"{title[:13]:>14}  " for title in columns))
    for name in names:
        line = f"{name:<{wide}}"
        for mine, where in columns.values():
            cost = _cost(mine, name, where)
            line += f"{cost[0]:>+14.1f}{' ~' if cost[1] > 0.05 else '  '}" if cost else " " * 16
        print(line)


def show_inside(args: argparse.Namespace) -> None:
    brains = [opened(brain) for brain in args.brains]
    with Rooms(brains, args.rooms, games=args.games) as rooms:
        moments = [rooms.moments(brain) for brain in brains]
    pulls = [look_inside(brain.network, seen) for brain, seen in zip(brains, moments)]
    tables = [groups(brain, blocks_of(brain), args) for brain in brains]
    names = list(dict.fromkeys(name for table in tables for name in table))
    wide = max(map(len, names)) + 2
    print("moves: how much the answer moves with these inputs, as a share of the whole")
    print("changes: in how many of the moments it answers something else when they are scrambled\n")
    print(" " * wide + "".join(f"{brain.name[:18]:>20}" for brain in brains))
    print(" " * wide + f"{'moves':>10}{'changes':>10}" * len(brains))
    for name in names:
        line = f"{name:<{wide}}"
        for brain, seen, pull, table in zip(brains, moments, pulls, tables):
            line += (f"{pull[table[name]].sum():>10.1%}{changes(brain.network, seen, table[name]):>10.1%}"
                     if name in table else " " * 20)
        print(line)
    if args.picture:
        if len({brain.recipe for brain in brains}) > 1:
            raise SystemExit("ERROR: a map needs AIs with the same list of inputs")
        picture = pictures.what_it_uses(blocks_of(brains[0]), np.mean(pulls, axis=0), real_game.sprite(0))
        title = f"What moves its answer: {', '.join(brain.name for brain in brains)}"
        _save(pictures.sheet([(title, picture)]), args.picture)


def draw_what_it_sees(args: argparse.Namespace) -> None:
    brain, others = opened(args.brain), [opened(other) for other in args.also]
    if args.tick is not None and args.tick % LOOK_TICKS:
        raise SystemExit(f"ERROR: it looks every {LOOK_TICKS} ticks, so --tick has to be a multiple of that")
    with Rooms([brain, *others], level=args.level) as rooms, tempfile.TemporaryDirectory() as folder:
        looks = {look.tick: look for look in rooms.follow(brain)}
        if args.tick is not None and args.tick not in looks:
            raise SystemExit(f"ERROR: this run on {args.level} has no tick {args.tick}; it ends at {max(looks)}")
        every = LOOK_TICKS if args.tick is not None else PHOTO_TICKS
        in_the_game = real_game.take(None if brain.from_the_game else args.brain[1], args.level, every, Path(folder))
        same = [abs(in_the_game[tick].x - look.x) + abs(in_the_game[tick].y - look.y) < 0.1
                for tick, look in looks.items() if tick in in_the_game]
        if not all(same):
            print(f"WARNING: the real game went another way after {same.index(False)} looks, so the pictures differ")
        if args.tick is None:
            _whole_run(args, brain, looks, in_the_game)
            return
        look, photo = looks[args.tick], in_the_game[args.tick]
        turned = look.facing < 0
        rows = [("What you see", photo.crop(pictures.Frame(), turned=turned))]
        for seen_by, inputs, notes in [(brain, look.inputs, args.note),
                                       *((other, rooms.seen_by(other, look), []) for other in others)]:
            rows.append((f"What {seen_by.name} sees", _view(seen_by, inputs.numpy(), look, photo.pose, notes)))
        _save(pictures.sheet(rows), args.out)


def _view(brain: Brain, inputs: np.ndarray, look: Look, pose: int, notes: list[str] = (),
          frame: pictures.Frame = pictures.Frame(), scale: int = 64) -> Image.Image:
    """What the AI sees, turned the way it gets it."""
    flips = "today" not in brain.recipe and "no mirror" not in brain.recipe
    facing = look.facing if not flips else 1
    across, down = look.x / 16 % 1, look.y / 16 % 1
    place = (1 - across if flips and look.facing < 0 else across, down)
    if facing < 0:
        frame = pictures.Frame(frame.ahead, frame.behind, frame.up, frame.down)
    words = [pictures.Note(float(x), float(y), colour, text.replace("\\n", "\n"))
             for x, y, colour, text in (note.split(",", 3) for note in notes)]
    return pictures.what_it_sees(blocks_of(brain), inputs, place, frame, real_game.sprite(pose, facing), words, scale)


def _whole_run(args: argparse.Namespace, brain: Brain, looks: dict[int, Look], photos: dict) -> None:
    """The game above and the AI's view below, from the end of the fade-in to the exit."""
    ticks = sorted(tick for tick in photos if tick >= FADE_IN)
    # The camera follows him exactly from left to right, and calmly up and down.
    heights = np.array([photos[tick].y for tick in ticks])
    weights = np.exp(-0.5 * (np.arange(-40, 41) / 9) ** 2)
    calm = np.convolve(np.pad(heights, 40, mode="edge"), weights / weights.sum(), "valid")
    pictured = []
    for tick, height in zip(ticks, np.clip(calm, heights - 60, heights + 60)):
        look = looks[max(seen for seen in looks if seen <= max(tick, min(looks)))]
        shift = (look.y - height) / 16
        frame = pictures.Frame(MOVING.behind, MOVING.ahead, MOVING.up + shift, MOVING.down - shift)
        view = _view(brain, look.inputs.numpy(), look, photos[look.tick].pose, frame=frame, scale=MOVING_SCALE)
        game = photos[tick].crop(MOVING, y=height, scale=MOVING_SCALE)
        picture = pictures.sheet([("What you see", game), (f"What {brain.name} sees", view)], MOVING_SCALE)
        _light(picture, look.press, view.height)
        pictured.append(picture)
    times = [round(1000 * PHOTO_TICKS / 60 * args.slow)] * len(pictured)
    times[-1] = 1200
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pictured[0].save(args.out, save_all=True, append_images=pictured[1:], duration=times, loop=0, quality=45, method=6)
    print(f"{args.out}: {len(pictured)} pictures, {args.out.stat().st_size / 1e6:.1f} MB")


def _light(picture: Image.Image, on: bool, view_height: int) -> None:
    """A light that is on while the AI holds jump."""
    right = picture.width - round(0.56 * MOVING_SCALE)
    middle = picture.height - round(0.56 * MOVING_SCALE) - view_height - round(0.62 * MOVING_SCALE)
    draw = ImageDraw.Draw(picture)
    draw.rounded_rectangle([right - 122, middle - 15, right, middle + 15], 9, (255, 138, 50) if on else (44, 42, 66))
    draw.text((right - 61, middle), "holds jump", pictures.NIGHT if on else (110, 110, 140), pictures.font(18), "mm")


def _save(picture: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    picture.save(path)
    print(f"{path}: {picture.width} x {picture.height}")


if __name__ == "__main__":
    main()
