# Which inputs does an AI use?

Status: active  
Last updated: 2026-12-30

There are three questions here, and each one needs its own test:

| Question | Test | Takes |
|---|---|---|
| What does it look at? | `inside`: follow its connections | about 20 seconds an AI |
| What does it miss when it's gone? | `uses`: scramble those inputs while it plays 1,500 rooms | about 15 seconds for each group of inputs |
| Could it learn to do without? | train three AIs without them and compare | about an hour on the PC |

`tools/inspect_ai.py` does the first two. It works for every AI from the game's room gym
(`tools/room_gym/` in the game repo), whatever its list of inputs is, and for the AI in the game.

```bash
# The quick look, with a map of what it looks at
.venv/bin/python tools/inspect_ai.py inside runs/room_gym/knows-the-levels --picture map.png

# What it loses without each block of inputs, and without a group of your own
.venv/bin/python tools/inspect_ai.py uses runs/room_gym/knows-the-levels --group "underneath=rays:2-6"

# Every feeler on its own, with a picture
.venv/bin/python tools/inspect_ai.py uses runs/room_gym/knows-the-levels --only rays --parts rays --picture feelers.png

# Whether a group matters on the ground, going up or coming down
.venv/bin/python tools/inspect_ai.py uses runs/room_gym/knows-the-levels --only rays --group "underneath=rays:2-6" --when
```

Parts count from 0. Feelers start straight ahead and turn down, so of 16 feelers 4 points straight
down and 8 straight back. Squares go row by row from the top left. Columns of the ground start under
the dragon.

## When an input can go

When three AIs trained without it do as well as three trained with it, **in every kind of room**. That
takes an hour, so use the quick tests to choose what is worth it: start with what costs nothing when it
is scrambled, in no kind of room and whatever the dragon is doing.

## How to read the answers

- **Rarely used is not unimportant.** `inside` counts every moment the same, so an input that decides
  one jump in every room looks small there. Trust `uses`, and look at its tables by kind of room and
  by what the dragon is doing (`--when`) before you call something useless.
- **One at a time can mislead.** Neighbours fill in for each other. After `--parts` the tool also scrambles
  everything that cost nothing on its own together. Trust that number more than all the zeros.
- **`inside` can also show too much.** Two inputs that say nearly the same can both look busy, although
  the AI would not miss either one. Use it for a first look, not for a decision.
- **Used is not the same as needed.** `uses` feeds the AI something false, so it also shows inputs that
  only repeat what another one says. An AI that learns without them may play as well, as it did below.
- **Mind the luck.** A `~` marks a change that a coin could have made. Two AIs with the same inputs
  also differ, by about 2.2 points, so compare three against three. Below 3.6 points a gap says nothing.

## An example: the 16 feelers

Three AIs with the squares, 16 feelers and the lines of the ground and the ceiling, 1,500 rooms each,
2026-12-30. The question was whether the feelers that point down are redundant, as the squares already
show what is below. Points lost:

| Scrambled | All rooms | Platforms over spikes | Shafts to climb |
|---|---:|---:|---:|
| all 16 feelers | -17 | -39 | -22 |
| the two that point ahead and down (22° and 45°) | -9 | -31 | -6 |
| the other 14 together | -5 | -7 | -17 |
| each of those 14 alone | 0 to -0.6 | | |

- **Two feelers do most of the work.** They point to where the dragon will land. They change its answer in only 7%
  of the moments (`inside`), and still cost 9 rooms in 100.
- **They only matter on the way up:** -9 points when they are scrambled only then, and nothing on the
  ground or coming down. Three out of four times the AI lets go of jump on the way up, and that decides
  how far the jump goes.
- **They matter because they are long.** Scrambled only where they end beyond the squares they cost 5.3
  points, and 1.8 where they end inside.
- **The other 14 looked useless one by one, and are not.** The climbing rooms show it best.
- **`inside` was half right, in seconds.** By the connections those two feelers are among the strongest. But the
  one straight ahead looks just as strong, and scrambling it alone costs nothing.

And could it do without? Three AIs each, trained from zero, rooms cleared:

| Trained with | New rooms | Rooms with bounce pads |
|---|---:|---:|
| all 16 feelers | 89.3% | 84% |
| all but the five underneath (45° to 135°) | 89.8% | 83% |
| no feelers | 88.8% | 79% |

So the AI leans on its feelers when it has them. When it does not, it learns to lean harder on the rest:
scrambling the ground costs those three 50 points instead of 35, and the squares 45 instead of 33.
The ones underneath are redundant, although scrambling them costs 6 points. Without any, only the rooms with
bounce pads get clearly worse. The owner keeps them all, as they reach further than the squares.

## Draw what it sees

```bash
# One moment: the game, what one AI sees, and what another would see there
.venv/bin/python tools/inspect_ai.py sees "the new AI=runs/room_gym/knows-the-levels" \
  --level 1-4 --tick 188 --out pit.png \
  --also "the AI in the game=../dragon-jump-remaster/godot/src/resources/ai/student_lean_stick_512.json"

# A whole run at half speed
.venv/bin/python tools/inspect_ai.py sees runs/room_gym/knows-the-levels --level 1-4 --out run.webp
```

The pictures are drawn only from the numbers the AI gets. When the dragon runs left, a new AI gets
everything mirrored. A single moment mirrors the game picture too, a whole run does not. The game opens
in a window for this, without sound, and the tool warns when the real run went another way than the one
in the gym.
