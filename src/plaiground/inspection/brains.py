"""An AI to look at: its network, and the list of inputs it reads."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class Brain:
    """`recipe` is a list of blocks of the room gym's inputs.py, or ["today"] for the AI in the game."""

    name: str
    recipe: tuple[str, ...]
    network: nn.Sequential
    # The game's own AI starts one look late and never gambles when it is stuck.
    from_the_game: bool = False
    # Whether a press counts once, as for a player, or is sent again for as long as it is held.
    players_button: bool = False

    @property
    def inputs(self) -> int:
        return self.network[0].in_features


def load(path: str | Path) -> Brain:
    """Opens a brain of the room gym (its folder), a distilled student (.pt), or the game's AI (.json)."""
    path = Path(path)
    if path.is_dir():
        path = path / "brain.pt"
    if not path.exists():
        raise SystemExit(f"ERROR: there is no AI at {path}")
    if path.suffix == ".json":
        return _from_the_game(path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if "policy" in saved:
        return Brain(path.parent.name, tuple(saved["inputs"]), _network(saved["policy"]),
                     players_button=saved.get("button") == "player")
    if saved.get("input_kind") == "onehot957":
        weights = {name.removeprefix("net."): value for name, value in saved["state_dict"].items()}
        return Brain(path.parent.name, ("today",), _network(weights), from_the_game=True)
    kind = saved.get("input_kind", "an unknown list of inputs")
    raise SystemExit(f"ERROR: {path} reads {kind}, which the room gym cannot make. It can play its own "
                     "brains and AIs with the 957 inputs of the game.")


def _network(weights: dict[str, torch.Tensor]) -> nn.Sequential:
    """Layers with a ReLU between them, as wide as the weights say."""
    numbers = sorted({int(name.split(".")[0]) for name in weights})
    layers: list[nn.Module] = []
    for number in numbers:
        weight = weights[f"{number}.weight"]
        layer = nn.Linear(weight.shape[1], weight.shape[0])
        layer.weight.data, layer.bias.data = weight.float(), weights[f"{number}.bias"].float()
        layers += [layer, nn.ReLU()]
    return nn.Sequential(*layers[:-1]).eval()


def _from_the_game(path: Path) -> Brain:
    about = json.loads(path.read_text(encoding="utf-8"))
    if about["input_size"] != 957:
        raise SystemExit(f"ERROR: {path} reads {about['input_size']} inputs. The room gym can only make the 957.")
    values = np.fromfile(path.with_name(about["weights"]["file"]), "<f4")[-about["weights"]["count"]:]
    sizes = [about["input_size"], *about["hidden_sizes"], about["output_size"]]
    weights, at = {}, 0
    for number, (inputs, outputs) in enumerate(zip(sizes, sizes[1:])):
        for name, shape in (("weight", (outputs, inputs)), ("bias", (outputs,))):
            count = int(np.prod(shape))
            weights[f"{number * 2}.{name}"] = torch.from_numpy(values[at:at + count].reshape(shape).copy())
            at += count
    return Brain(about["model_name"], ("today",), _network(weights), from_the_game=True)
