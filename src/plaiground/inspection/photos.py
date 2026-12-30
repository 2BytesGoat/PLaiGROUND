"""Pictures of the real game while an AI plays a level, to put next to what the AI sees.

It plays in a throwaway copy with its own save folder, without sound and with its window minimised.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .pictures import Frame
from .rooms import GAME_REPO, game_tools

SPRITES = GAME_REPO / "godot/assets/characters/player/player_v3.png"
SPRITE_SIZE = 32
PHOTO = re.compile(r"PHOTO tick=(\d+) x=(\S+) y=(\S+) facing=(-?\d+) left=(\S+) top=(\S+) tile=(\S+) frame=(\d+)")
# A launch freezes now and then.
TRIES, SECONDS = 3, 150


@dataclass(frozen=True)
class Photo:
    tick: int
    x: float
    y: float
    facing: int
    left: float
    top: float
    tile: float
    pose: int
    file: Path

    def crop(self, frame: Frame, y: float | None = None, scale: int = 64, turned: bool = False) -> Image.Image:
        """The part around the dragon, as large as a picture of what the AI sees. `turned` has more room
        on the left, for a dragon that runs there. `y` is the height to look at, the dragon's if not given."""
        wide, high = frame.size
        behind = frame.ahead if turned else frame.behind
        left = self.left + (self.x / 16 - behind) * self.tile
        top = self.top + ((self.y if y is None else y) / 16 - frame.up) * self.tile
        box = [round(value) for value in (left, top, left + wide * self.tile, top + high * self.tile)]
        with Image.open(self.file) as picture:
            return picture.convert("RGB").crop(box).resize((round(wide * scale), round(high * scale)), Image.NEAREST)


def sprite(pose: int, facing: int = 1) -> Image.Image | None:
    """The dragon itself, in one of its poses."""
    if not SPRITES.exists():
        return None
    with Image.open(SPRITES) as poses:
        left = pose * SPRITE_SIZE
        found = poses.convert("RGBA").crop((left, 0, left + SPRITE_SIZE, SPRITE_SIZE))
    return found if facing > 0 else found.transpose(Image.FLIP_LEFT_RIGHT)


def take(brain_path: Path | None, level: str, every: int, folder: Path) -> dict[int, Photo]:
    """Photos of every `every` ticks of one run, by tick. Without a brain the AI in the game plays."""
    folder.mkdir(parents=True, exist_ok=True)
    for _ in range(TRIES):
        log = _play(brain_path, level, every, folder)
        if "PHOTOS_DONE" in log:
            photos = [Photo(int(tick), float(x), float(y), int(facing), float(left), float(top), float(tile),
                            int(pose), folder / f"{int(tick):05d}.png")
                      for tick, x, y, facing, left, top, tile, pose in PHOTO.findall(log)]
            return {photo.tick: photo for photo in photos}
    raise SystemExit(f"ERROR: the game did not get through {level}. The end of its log:\n{log[-1500:]}")


def _play(brain_path: Path | None, level: str, every: int, folder: Path) -> str:
    tools = game_tools()
    godot = tools.probes.resolve_godot()
    with tempfile.TemporaryDirectory(prefix="plaiground-photos.") as work:
        project = Path(work) / "godot"
        tools.room_test.prepare_copy(godot, project, [], brain=brain_path)
        (project / "override.cfg").unlink()
        shutil.copy(Path(__file__).with_name("photographer.gd"), project)
        settings = project / "project.godot"
        text = settings.read_text(encoding="utf-8")
        text = _add(text, "autoload", 'Photographer="*res://photographer.gd"')
        settings.write_text(_add(text, "display", "window/size/no_focus=true\nwindow/size/mode=1"), encoding="utf-8")
        env = {**os.environ, "HOME": work, "XDG_DATA_HOME": work, "APPDATA": work,
               "PHOTO_EVERY": str(every), "PHOTO_FOLDER": str(folder.resolve())}
        command = [godot, "--path", str(project), "--ai", f"--level={level}", "--audio-driver", "Dummy",
                   "--fixed-fps", "60"]
        try:
            run = subprocess.run(command, env=env, capture_output=True, text=True, timeout=SECONDS, check=False)
        except subprocess.TimeoutExpired as late:
            return (late.stdout or b"").decode(errors="replace")
        return run.stdout + run.stderr


def _add(settings: str, section: str, line: str) -> str:
    """Adds a line at the end of a section of project.godot, after the game's own."""
    head, found, tail = settings.partition(f"[{section}]\n")
    if not found:
        raise SystemExit(f"ERROR: project.godot has no [{section}] section any more")
    body, following, rest = tail.partition("\n[")
    return f"{head}{found}{body.rstrip()}\n{line}\n{following}{rest}"
