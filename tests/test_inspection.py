"""Tests for looking at an AI. None of them needs the game."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from plaiground.inspection import changes, load, look_inside, luck, pick, pictures, scramble, split

WIDTHS = {"view 3 3 3 3": 294, "rays 16 12": 48, "ground 14": 75, "body": 8, "path": 8, "far": 4,
          "no mirror": 0, "novelty 3": 7}
MIX = ["view 3 3 3 3", "rays 16 12", "ground 14", "body", "path", "far"]


def network(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for inputs, outputs in zip(sizes, sizes[1:]):
        layers += [nn.Linear(inputs, outputs), nn.ReLU()]
    return nn.Sequential(*layers[:-1])


class BlocksTest(unittest.TestCase):
    def test_every_input_belongs_to_one_block_and_one_part(self) -> None:
        for recipe, size in ((MIX, 437), (["today"], 957), ([*MIX, "no mirror", "novelty 3"], 444)):
            blocks = split(recipe, WIDTHS.get)
            self.assertEqual([column for block in blocks for column in block.columns], list(range(size)))
            for block in blocks:
                parts = sorted(column for part in block.parts for column in part)
                self.assertEqual(parts, list(block.columns), block.name)

    def test_parts_are_what_a_person_would_point_at(self) -> None:
        count = {block.name: len(block.parts) for block in split(MIX, WIDTHS.get)}
        self.assertEqual(count, {"view": 49, "rays": 16, "ground": 15, "body": 8, "path": 8, "far": 4})
        today = {block.name: len(block.parts) for block in split(["today"], WIDTHS.get)}
        self.assertEqual((today["view"], today["rays"]), (49, 8))

    def test_a_group_joins_parts_and_blocks(self) -> None:
        blocks = split(MIX, WIDTHS.get)
        self.assertEqual(pick(blocks, "two=rays:0,2-3"), ("two", [294, 295, 296, *range(300, 306)]))
        self.assertEqual(len(pick(blocks, "both=rays+ground")[1]), 48 + 75)
        self.assertEqual(pick(blocks, "ground:0")[1], [342, 357, 372, 387, 402])
        for wrong in ("x=rays:16", "x=nothing:1"):
            with self.assertRaises(ValueError):
                pick(blocks, wrong)


class MeasuresTest(unittest.TestCase):
    def test_scrambling_only_touches_its_columns_and_keeps_real_values(self) -> None:
        inputs = torch.arange(200.0).reshape(50, 4)
        before = inputs.clone()
        mixed = scramble([1, 3])(inputs)
        self.assertTrue(torch.equal(inputs, before))
        self.assertTrue(torch.equal(mixed[:, [0, 2]], before[:, [0, 2]]))
        self.assertFalse(torch.equal(mixed[:, 1], before[:, 1]))
        self.assertTrue(torch.equal(mixed[:, [1, 3]].sort(0).values, before[:, [1, 3]]))
        # Both came from the same other dragon.
        self.assertTrue(torch.equal(mixed[:, 3] - mixed[:, 1], torch.full((50,), 2.0)))

    def test_scrambling_hurts_only_through_inputs_that_decide(self) -> None:
        inputs = torch.randn(2000, 3, generator=torch.Generator().manual_seed(1))
        right = inputs[:, 0] > 0
        self.assertLess(float(((scramble([0])(inputs)[:, 0] > 0) == right).float().mean()), 0.6)
        self.assertEqual(float(((scramble([1, 2])(inputs)[:, 0] > 0) == right).float().mean()), 1.0)

    def test_inside_finds_the_input_that_moves_the_answer(self) -> None:
        brain = network([3, 2])
        brain[0].weight.data = torch.tensor([[0.0, 0.0, 1.0], [2.0, 0.0, 1.0]])
        moments = torch.randn(500, 3, generator=torch.Generator().manual_seed(1))
        moments[:, 1] = 4.0
        # The last input is connected, but it moves both answers alike. The second one never changes.
        np.testing.assert_allclose(look_inside(brain, moments), [1, 0, 0], atol=1e-6)
        self.assertGreater(changes(brain, moments, [0]), 0.3)
        self.assertEqual(changes(brain, moments, [1, 2]), 0.0)

    def test_luck(self) -> None:
        self.assertEqual(luck(5, 5), 1.0)
        self.assertEqual(luck(0, 0), 1.0)
        self.assertLess(luck(20, 2), 0.001)
        self.assertGreater(luck(12, 8), 0.05)


class BrainsTest(unittest.TestCase):
    def test_a_brain_answers_the_same_after_loading(self) -> None:
        inputs = torch.randn(5, 957)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "mix-1"
            folder.mkdir()
            trained, student = network([437, 8, 8, 2]), network([957, 6, 2])
            torch.save({"inputs": MIX, "policy": trained.state_dict()}, folder / "brain.pt")
            brain = load(folder)
            self.assertEqual((brain.name, list(brain.recipe), brain.from_the_game), ("mix-1", MIX, False))
            torch.testing.assert_close(brain.network(inputs[:, :437]), trained(inputs[:, :437]))

            parts = [part.detach().numpy().ravel() for layer in (student[0], student[2]) for part in (layer.weight, layer.bias)]
            values = np.concatenate(parts).astype("<f4")
            # The real file has a few bytes of its own before the weights.
            (folder / "game.bin").write_bytes(b"DJW1" + values.tobytes())
            about = {"model_name": "game", "input_size": 957, "hidden_sizes": [6], "output_size": 2,
                     "weights": {"file": "game.bin", "count": len(values)}}
            (folder / "game.json").write_text(json.dumps(about), encoding="utf-8")
            game = load(folder / "game.json")
            self.assertTrue(game.from_the_game)
            torch.testing.assert_close(game.network(inputs), student(inputs))

    def test_an_ai_that_cannot_play_in_the_gym_says_so(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "student.pt"
            torch.save({"input_kind": "raw191", "state_dict": {}}, path)
            for wrong in (path, Path(tmp) / "missing.pt"):
                with self.assertRaises(SystemExit):
                    load(wrong)


class PicturesTest(unittest.TestCase):
    def test_every_list_of_inputs_can_be_drawn(self) -> None:
        for recipe in (MIX, ["today"], ["view 4 12 6 6", "novelty 3"]):
            blocks = split(recipe, (WIDTHS | {"view 4 12 6 6": 17 * 13 * 6}).get)
            size = sum(len(block.columns) for block in blocks)
            values = np.random.default_rng(1).integers(0, 2, size).astype(np.float32)
            frame = pictures.Frame(3, 5, 2, 2)
            seen = pictures.what_it_sees(blocks, values, (0.5, 0.5), frame, notes=[pictures.Note(0, 0, "blue", "x")], scale=16)
            self.assertEqual(seen.size, (128, 64))
            used = pictures.what_it_uses(blocks, values / values.sum(), scale=16)
            self.assertEqual(pictures.sheet([("sees", seen), ("uses", used)], 16).width, used.width + 2 * 9)

    def test_a_feeler_ends_where_it_touched(self) -> None:
        blocks = split(["rays 4 4"], lambda _entry: 12)
        # Straight ahead it touches something solid two squares away, the others touch nothing.
        values = np.array([1 - 7 / 16, 1, 0, 1 / 16, 0, 0, 1 / 16, 0, 0, 1 / 16, 0, 0], np.float32)
        seen = np.asarray(pictures.what_it_sees(blocks, values, (0.5, 0.5), pictures.Frame(3, 5, 2, 2), scale=32))
        self.assertEqual(tuple(seen[2 * 32, 5 * 32]), pictures.WHITE)
        self.assertNotEqual(tuple(seen[2 * 32, 6 * 32]), pictures.WHITE)

    def test_feelers_that_were_left_out_leave_a_gap(self) -> None:
        degrees = {"rays 16 12 3 13": [0, 22.5, 45, 315, 337.5], "rays 4 4": [0, 90, 180, 270]}
        for recipe, angles in degrees.items():
            block = split([recipe], lambda _entry: 3 * len(angles))[0]
            self.assertEqual(len(block.parts), len(angles))
            np.testing.assert_allclose(np.degrees(pictures._angles(block)), angles)

    def test_only_the_parts_that_cost_rooms_stand_out(self) -> None:
        blocks = split(["rays 4 4"], lambda _entry: 12)
        # Only the feeler that points straight down costs anything. Two squares out, it is the thick one.
        picture = np.asarray(pictures.what_it_misses(blocks, {"rays": [0, 6.5, 0, 0]}, scale=32))
        lit = np.abs(picture.astype(int) - pictures.NIGHT).sum(2) > 60
        middle_x, middle_y = round(4.9 * 32), round(4.4 * 32)
        across_down, across_ahead = lit[middle_y + 64].sum(), lit[:, middle_x + 64].sum()
        self.assertGreater(across_down, 3 * across_ahead)
        self.assertGreater(across_ahead, 0)

    def test_squares_and_columns_get_their_points_too(self) -> None:
        blocks = split(MIX, WIDTHS.get)
        lost = {"view": [0.0] * 48 + [9.0], "ground": [3.0] * 15, "rays": [0.0] * 16}
        wide, high = pictures.what_it_misses(blocks, lost, scale=16).size
        self.assertEqual((wide, high), (round((4.9 + 15) * 16), round((4.4 + 5.6) * 16)))


if __name__ == "__main__":
    unittest.main()
