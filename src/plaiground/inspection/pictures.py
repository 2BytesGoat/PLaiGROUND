"""Pictures of what an AI sees, and of what it uses, drawn only from its inputs.

Everything is placed in squares from the dragon: x is ahead and y is down. An AI whose view is
flipped always looks to the right, and so does its picture. Blocks this file cannot draw are left out.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .blocks import TODAY_RAYS, Block

SMOOTH = 2  # drawn this much larger and then shrunk, for smooth lines
NIGHT, CARD, FOG, EMPTY = (13, 12, 24), (27, 25, 44), (23, 22, 38), (40, 42, 66)
SOLID, SOLID_EDGE = (118, 126, 160), (150, 158, 192)
RED, GREEN, BLUE, PINK = (255, 86, 86), (120, 214, 92), (104, 190, 255), (255, 92, 190)
WHITE, SOFT, YELLOW, ORANGE, CYAN = (244, 244, 252), (168, 170, 196), (255, 212, 84), (255, 158, 74), (84, 224, 214)
COLOURS = {"red": RED, "green": GREEN, "blue": BLUE, "pink": PINK, "white": WHITE, "soft": SOFT, "orange": ORANGE}
HEAT = ((40, 42, 66), (120, 52, 96), (222, 84, 74), (255, 170, 70), (255, 240, 170))
AROUND = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
# The game's own kinds of tiles, for the list of the AI in the game.
TODAY_KINDS = {1: "solid", 3: "kills", 4: "exit", 5: "solid", 6: "pad", 8: "solid", 9: "crumbles",
               10: "card", 11: "card", 12: "card", 13: "card"}
TODAY_REACH, TODAY_RAYS_START = 8.0, -0.5
RAY_STEPS = 4  # the room gym's feelers feel four times in every square
GROUND_REACH = 10


@dataclass(frozen=True)
class Note:
    """Words on a picture, in squares from the dragon."""

    x: float
    y: float
    colour: str
    text: str


@dataclass(frozen=True)
class Frame:
    """How many squares a picture shows behind the dragon, ahead of it, above and below."""

    behind: float = 6.2
    ahead: float = 15.8
    up: float = 5.5
    down: float = 4.1

    @property
    def size(self) -> tuple[float, float]:
        return self.behind + self.ahead, self.up + self.down


@dataclass
class Panel:
    frame: Frame
    scale: int = 64  # pixels for one square
    sprites: list[tuple[Image.Image, float, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.size = tuple(round(side * self.scale) for side in self.frame.size)
        self.dots = self.scale * SMOOTH
        self.image = Image.new("RGB", tuple(side * SMOOTH for side in self.size), NIGHT)
        self.draw = ImageDraw.Draw(self.image, "RGBA")

    def at(self, x: float, y: float) -> tuple[float, float]:
        return (x + self.frame.behind) * self.dots, (y + self.frame.up) * self.dots

    def line(self, start: Sequence[float], end: Sequence[float], colour: tuple, width: float) -> None:
        a, b, thick = self.at(*start), self.at(*end), max(1, round(width * self.dots))
        self.draw.line([a, b], colour, thick)
        for x, y in (a, b):
            self.draw.ellipse([x - thick / 2, y - thick / 2, x + thick / 2, y + thick / 2], colour)

    def dot(self, place: Sequence[float], colour: tuple, radius: float) -> None:
        (x, y), r = self.at(*place), radius * self.dots
        self.draw.ellipse([x - r, y - r, x + r, y + r], colour)

    def box(self, x: float, y: float, wide: float, high: float, colour: tuple, corner: float = 0.12,
            edge: tuple | None = None) -> None:
        self.draw.rounded_rectangle([*self.at(x, y), *self.at(x + wide, y + high)], corner * self.dots, colour,
                                    edge, round(0.04 * self.dots) if edge else 0)

    def shape(self, corners: Sequence[Sequence[float]], colour: tuple) -> None:
        self.draw.polygon([self.at(*corner) for corner in corners], colour)

    def glow(self, x: float, y: float, wide: float, high: float, colour: tuple) -> None:
        """A strip that is bright at y and fades out towards y + high, which may be up."""
        left, top = (round(value) for value in self.at(x, min(y, y + high)))
        right, bottom = (round(value) for value in self.at(x + wide, max(y, y + high)))
        fade = np.linspace(1, 0, bottom - top) if high > 0 else np.linspace(0, 1, bottom - top)
        mask = np.repeat((fade**1.4 * 95).astype(np.uint8)[:, None], right - left, 1)
        self.image.paste(Image.new("RGB", (right - left, bottom - top), colour), (left, top), Image.fromarray(mask))

    def write(self, x: float, y: float, text: str, colour: tuple, size: float = 0.53, anchor: str = "la") -> None:
        self.draw.multiline_text(self.at(x, y), text, colour, font(round(size * self.dots)), anchor,
                                 spacing=0.03 * self.dots, stroke_width=round(0.08 * self.dots), stroke_fill=NIGHT)

    def finish(self) -> Image.Image:
        result = self.image.resize(self.size, Image.LANCZOS)
        for sprite, x, y in self.sprites:
            large = sprite.resize([round(side / 16 * self.scale) for side in sprite.size], Image.NEAREST)
            corner = [round(value / SMOOTH - side / 2) for value, side in zip(self.at(x, y), large.size)]
            result.paste(large, corner, large)
        return result


def font(size: int) -> ImageFont.FreeTypeFont:
    for path, index in (("/System/Library/Fonts/Avenir Next.ttc", 2),
                        ("/usr/share/fonts/noto/NotoSans-SemiBold.ttf", 0)):
        if Path(path).exists():
            return ImageFont.truetype(path, size, index=index)
    return ImageFont.load_default(size)


def what_it_sees(blocks: Sequence[Block], inputs: np.ndarray, place: tuple[float, float], frame: Frame = Frame(),
                 sprite: Image.Image | None = None, notes: Sequence[Note] = (), scale: int = 64) -> Image.Image:
    """`place` is where in its own square the dragon is, from 0 to 1, ahead and down."""
    panel = Panel(frame, scale)
    _fog(panel, place)
    by_name = {block.name: block for block in blocks}
    if "far" in by_name:
        by_name.pop("path", None)  # the path further on starts with the next step
    for name, draw in _DRAW.items():
        if name in by_name:
            draw(panel, by_name[name], inputs[list(by_name[name].columns)], place)
    if sprite is None:
        panel.dot((0, 0), ORANGE, 0.35)
    else:
        panel.sprites.append((sprite, 0, -0.5))
    for note in notes:
        panel.write(note.x, note.y, note.text, COLOURS[note.colour])
    return panel.finish()


def _fog(panel: Panel, place: tuple[float, float]) -> None:
    """Dots on what it gets no number about."""
    wide, high = panel.frame.size
    for down in range(int(-panel.frame.up) - 2, int(high) + 2):
        for ahead in range(int(-panel.frame.behind) - 2, int(wide) + 2):
            panel.dot((ahead - place[0] + 0.5, down - place[1] + 0.5), FOG, 0.055)


def _square(panel: Panel, x: float, y: float, kind: str | None, phase: float = 1.0) -> None:
    panel.box(x + 0.03, y + 0.03, 0.94, 0.94, EMPTY)
    if kind == "solid":
        panel.box(x + 0.03, y + 0.03, 0.94, 0.94, SOLID, edge=SOLID_EDGE)
    elif kind == "kills":
        _spikes(panel, x, y)
    elif kind == "crumbles":
        faded = tuple(round(e + (c - e) * (0.35 + 0.65 * phase)) for c, e in zip(ORANGE, EMPTY))
        panel.box(x + 0.03, y + 0.03, 0.94, 0.94, faded, edge=ORANGE)
    elif kind == "card":
        panel.box(x + 0.25, y + 0.16, 0.5, 0.69, YELLOW, 0.08)
    elif kind == "pad":
        panel.box(x + 0.1, y + 0.6, 0.8, 0.3, CYAN, 0.1)
    elif kind == "exit":
        panel.dot((x + 0.5, y + 0.5), PINK, 0.38)


def _spikes(panel: Panel, x: float, y: float) -> None:
    for left in (0.09, 0.37, 0.65):
        panel.shape([(x + left, y + 0.91), (x + left + 0.13, y + 0.25), (x + left + 0.25, y + 0.91)], RED)


def _draw_view(panel: Panel, block: Block, values: np.ndarray, place: tuple) -> None:
    today = not block.numbers
    behind, front, up, down = block.numbers or (3, 3, 3, 3)
    across = behind + front + 1
    for number, cell in enumerate(values.reshape(len(block.parts), -1)):
        x, y = number % across - behind - place[0], number // across - up - place[1]
        if today:
            _square(panel, x, y, TODAY_KINDS.get(int(cell.argmax())))
            continue
        solid, kills, phase, card, pad, leaves = cell
        kind = ("crumbles" if solid and phase > 0 else "solid" if solid else "kills" if kills else
                "card" if card else "pad" if pad else "exit" if leaves else None)
        _square(panel, x, y, kind, float(phase))
    corner = panel.at(-behind - place[0] - 0.06, -up - place[1] - 0.06)
    other = panel.at(front + 1 - place[0] + 0.06, down + 1 - place[1] + 0.06)
    panel.draw.rounded_rectangle([*corner, *other], 0.19 * panel.dots, None, (255, 255, 255, 110),
                                 max(1, round(0.035 * panel.dots)))


def _draw_ground(panel: Panel, _block: Block, values: np.ndarray, place: tuple) -> None:
    heights, kills, crumbles, roofs, roof_kills = values.reshape(5, -1)
    for ahead in range(len(heights)):
        x, low, high = ahead - place[0], round(heights[ahead] * GROUND_REACH), round(roofs[ahead] * GROUND_REACH)
        if low < GROUND_REACH:
            colour, y = RED if kills[ahead] else ORANGE if crumbles[ahead] else GREEN, low - place[1]
            panel.glow(x, y, 1, 0.8, colour)
            panel.draw.rectangle([*panel.at(x - 0.01, y - 0.01), *panel.at(x + 1.01, y + 0.12)], colour)
            if kills[ahead]:
                _spikes(panel, x, y)
        if high > -GROUND_REACH:
            colour, y = RED if roof_kills[ahead] else GREEN, high + 1 - place[1]
            panel.glow(x, y, 1, -0.8, colour)
            panel.draw.rectangle([*panel.at(x - 0.01, y - 0.12), *panel.at(x + 1.01, y + 0.01)], colour)


def _draw_rays(panel: Panel, block: Block, values: np.ndarray, _place: tuple) -> None:
    today = not block.numbers
    if today:
        near_and_hit, kinds = values[:2 * TODAY_RAYS].reshape(-1, 2), values[2 * TODAY_RAYS:].reshape(TODAY_RAYS, -1)
        found = [((1 - near) * TODAY_REACH if hit else TODAY_REACH, hit and kind[1] != 1, hit and kind[1] == 1)
                 for (near, hit), kind in zip(near_and_hit, kinds)]
    else:
        marks = block.numbers[1] * RAY_STEPS
        found = [((1 - near) * marks / RAY_STEPS + 1 / RAY_STEPS, solid, kills)
                 for near, solid, kills in values.reshape(-1, 3)]
    start = np.array([0.0, TODAY_RAYS_START if today else 0.0])
    for (far, solid, kills), angle in zip(found, _angles(block)):
        end = start + far * np.array([np.cos(angle), np.sin(angle)])
        if solid or kills:
            panel.line(start, end, (*BLUE, 235), 0.047)
            panel.dot(end, RED if kills else WHITE, 0.13)
        else:
            _fading_line(panel, start, end)


def _angles(block: Block) -> np.ndarray:
    """Feelers start straight ahead and turn down. "rays 16 12 3 13" leaves out numbers 3 to 13."""
    count, _reach, first, last = (*block.numbers, 1, 0)[:4] if block.numbers else (TODAY_RAYS, 0, 1, 0)
    return np.array([number for number in range(count) if not first <= number <= last]) * 2 * np.pi / count


def _fading_line(panel: Panel, start: np.ndarray, end: np.ndarray) -> None:
    solid = start + 0.7 * (end - start)
    panel.line(start, solid, (*BLUE, 235), 0.047)
    for step in range(24):
        a, b = (solid + (end - solid) * part / 24 for part in (step, step + 1))
        panel.draw.line([panel.at(*a), panel.at(*b)], (*BLUE, int(235 * (1 - step / 24))),
                        max(1, round(0.047 * panel.dots)))


def _draw_path(panel: Panel, _block: Block, values: np.ndarray, place: tuple) -> None:
    middle = np.array([0.5 - place[0], 0.5 - place[1]])
    for way, value in zip(np.array(AROUND, float), values):
        if value < 0 and value == values.min():
            way /= np.linalg.norm(way)
            _arrow(panel, middle + way * 0.94, middle + way * 1.69)


def _draw_far(panel: Panel, _block: Block, values: np.ndarray, place: tuple) -> None:
    middle = np.array([0.5 - place[0], 0.5 - place[1]])
    points = [middle + spot * 8 for spot in values.reshape(-1, 2)]
    first = points[0] - middle
    length = np.linalg.norm(first)
    if length < 1e-6:
        return
    _dashes(panel, [middle + first / length * min(1.06, length), *points])
    panel.dot(points[0], PINK, 0.16)
    last = points[-1] - points[-2]
    if np.linalg.norm(last) > 1e-6:
        _head(panel, points[-1] + last / np.linalg.norm(last) * 0.3, last / np.linalg.norm(last))


def _arrow(panel: Panel, start: np.ndarray, end: np.ndarray) -> None:
    way = (end - start) / np.linalg.norm(end - start)
    panel.line(start, end - way * 0.2, PINK, 0.106)
    _head(panel, end, way)


def _head(panel: Panel, tip: np.ndarray, way: np.ndarray) -> None:
    side = np.array([-way[1], way[0]])
    panel.shape([tip, tip - way * 0.42 + side * 0.24, tip - way * 0.42 - side * 0.24], PINK)


def _dashes(panel: Panel, points: list[np.ndarray], dash: float = 0.25, gap: float = 0.225) -> None:
    drawing, left = True, dash
    for a, b in zip(points, points[1:]):
        length, done = float(np.linalg.norm(b - a)), 0.0
        while done < length - 1e-9:
            step = min(left, length - done)
            if drawing:
                panel.line(a + (b - a) * done / length, a + (b - a) * (done + step) / length, PINK, 0.094)
            done, left = done + step, left - step
            if left <= 1e-9:
                drawing = not drawing
                left = dash if drawing else gap


_DRAW = {"view": _draw_view, "ground": _draw_ground, "rays": _draw_rays, "path": _draw_path, "far": _draw_far}


def what_it_uses(blocks: Sequence[Block], use: np.ndarray, sprite: Image.Image | None = None,
                 scale: int = 64) -> Image.Image:
    """A map of how much each input counts: `use` holds one number for each, as shares of the whole.

    Squares and columns glow by their share, and feelers grow with it. What has no place on the map
    is listed next to it. Colours go from the least to the most used part of the whole list."""
    by_part = {block: np.array([use[list(part)].sum() for part in block.parts]) for block in blocks}
    view = next((block for block in blocks if block.name == "view"), None)
    ground = next((block for block in blocks if block.name == "ground"), None)
    behind, front, up, down = (view.numbers if view and view.numbers else (3, 3, 3, 3))
    ahead = max(front, ground.numbers[0] if ground else 0)
    panel = Panel(Frame(behind + 1.2, ahead + 11.5, up + 2.6, down + 2.6), scale)
    mapped = [by_part[block] for block in blocks if block.name in ("view", "ground")]
    top = max((shares.max() for shares in mapped), default=1.0) or 1.0

    if view:
        for number, share in enumerate(by_part[view]):
            x, y = number % (behind + front + 1) - behind - 0.5, number // (behind + front + 1) - up - 0.5
            panel.box(x + 0.03, y + 0.03, 0.94, 0.94, _heat(share / top))
    if ground:
        for column, part in enumerate(ground.parts):
            for y, inputs in ((down + 1.0, part[:3]), (-up - 1.9, part[3:])):
                panel.box(column - 0.47, y, 0.94, 0.9, _heat(use[list(inputs)].sum() / top))
        panel.write(front + 0.9, down + 0.25, "the ground, column by column", SOFT, 0.42)
        panel.write(front + 0.9, -up - 0.85, "the ceiling", SOFT, 0.42)
    for block in blocks:
        if block.name == "rays":
            longest = by_part[block].max() or 1.0
            for share, angle in zip(by_part[block], _angles(block)):
                end = np.array([np.cos(angle), np.sin(angle)]) * (0.6 + 2.6 * share / longest)
                panel.line((0, 0), end, (*BLUE, 235), 0.03 + 0.1 * share / longest)
                panel.dot(end, WHITE, 0.05 + 0.07 * share / longest)
    if sprite is None:
        panel.dot((0, 0), ORANGE, 0.35)
    else:
        panel.sprites.append((sprite, 0, -0.5))
    _shares(panel, by_part, ahead + 1.4)
    return panel.finish()


def what_it_misses(blocks: Sequence[Block], lost: dict[str, Sequence[float]], sprite: Image.Image | None = None,
                   notes: Sequence[str] = (), scale: int = 64) -> Image.Image:
    """A map of the points each part costs when it is scrambled. `lost` has them for every part of a block,
    by the block's name. A part that costs nothing stays thin and dark, the others get their number.
    `notes` are lines to write below the map."""
    named = {block.name: block for block in blocks if block.name in lost}
    behind, front, up, down = (named["view"].numbers or (3, 3, 3, 3)) if "view" in named else (3, 3, 3, 3)
    columns = len(lost.get("ground", ()))
    bottom = down + (2.6 if columns else 1.4)
    panel = Panel(Frame(behind + 1.9, max(front + 1.9, columns), up + 1.4, bottom + 0.8 * len(notes)), scale)
    top = max(max(points) for points in lost.values()) or 1.0

    def number(x: float, y: float, points: float, size: float) -> None:
        if points > 0:
            panel.write(x, y, f"-{points:.1f}", WHITE, size, "mm")

    for place, points in enumerate(lost.get("view", ())):
        x, y = place % (behind + front + 1) - behind, place // (behind + front + 1) - up
        panel.box(x - 0.47, y - 0.47, 0.94, 0.94, _heat(points / top))
        number(x, y, points, 0.34)
    for column, points in enumerate(lost.get("ground", ())):
        panel.box(column - 0.47, down + 1.0, 0.94, 0.9, _heat(points / top))
        number(column, down + 1.45, points, 0.34)
    for points, angle in zip(lost.get("rays", ()), _angles(named["rays"]) if "rays" in named else ()):
        way = np.array([np.cos(angle), np.sin(angle)])
        colour = _heat(0.42 + 0.38 * points / top) if points > 0 else SOLID
        panel.line(way * 0.7, way * 3.1, colour, 0.05 + 0.3 * points / top)
        number(*(way * 3.85), points, 0.6)
    for row, note in enumerate(notes):
        panel.write(-panel.frame.behind + 0.45, bottom + 0.8 * row - 0.2, note, SOFT, 0.5)
    if sprite is None:
        panel.dot((0, 0), ORANGE, 0.35)
    else:
        panel.sprites.append((sprite, 0, -0.5))
    return panel.finish()


def _shares(panel: Panel, by_part: dict[Block, np.ndarray], x: float) -> None:
    """How much each block counts as a whole, the largest first."""
    totals = sorted(((shares.sum(), block.plain_name) for block, shares in by_part.items()), reverse=True)
    for row, (share, name) in enumerate(totals):
        y = -panel.frame.up + 0.7 + row * 1.12
        panel.write(x, y, f"{name}  {share:.0%}", WHITE, 0.42)
        panel.box(x, y + 0.62, max(0.05, 9.3 * share / totals[0][0]), 0.2, _heat(0.75), 0.08)


def _heat(share: float) -> tuple[int, int, int]:
    place = min(max(float(share), 0.0), 1.0) * (len(HEAT) - 1)
    step = min(int(place), len(HEAT) - 2)
    return tuple(round(a + (b - a) * (place - step)) for a, b in zip(HEAT[step], HEAT[step + 1]))


def sheet(rows: Sequence[tuple[str, Image.Image]], scale: int = 64) -> Image.Image:
    """Pictures under each other, each with its title."""
    margin, title, gap = round(0.56 * scale), round(1.34 * scale), round(0.4 * scale)
    wide = max(image.width for _name, image in rows)
    high = sum(image.height + title for _name, image in rows) + gap * (len(rows) - 1) + margin
    result = Image.new("RGB", (wide + 2 * margin, high), CARD)
    draw, y = ImageDraw.Draw(result), 0
    for name, image in rows:
        size = round(0.69 * scale)
        while size > 8 and draw.textlength(name, font(size)) > wide:
            size -= 1
        draw.text((margin + 0.06 * scale, y + title / 2 + 0.1 * scale), name, WHITE, font(size), "lm")
        y += title
        result.paste(image, (margin, y), _round_corners(image.size, round(0.28 * scale)))
        y += image.height + gap
    return result


def _round_corners(size: tuple[int, int], radius: int) -> Image.Image:
    large = Image.new("L", (size[0] * 2, size[1] * 2), 0)
    ImageDraw.Draw(large).rounded_rectangle([0, 0, large.width - 1, large.height - 1], radius * 2, 255)
    return large.resize(size, Image.LANCZOS)
