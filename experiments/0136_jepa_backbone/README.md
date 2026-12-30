# 0136: does a JEPA save training time as a backbone?

Status: **complete; not enough**, it halves the training of the same network, but the 440 numbers are faster still  
Date: 2026-12-30  
Game: `main` @ `481ec0b9` (its room gym, `tools/room_gym`). This repo: `neat` @ `3f6dde3`  
Parent: [`0135`](../0135_room_summary_three_jobs/README.md)

## Question

In 0135 a JEPA slowed a new network down, but it had learned from examples sorted by view, which turned out to hurt it.
Does the better one, which was not sorted, save training time when a new network learns on top of it?

## Rule, written down before the result

It wins if the new network clears **90% of new rooms within 2.5 million decisions**, half of what the 440 numbers and
the normal network need from zero. Only then the next step: a JEPA that has seen nothing but random play.

## Setup

The summary is `guess-unsorted` from 0135: 32 numbers from a window of 20 by 17 squares, learned by guessing the next
moment and the points in 28 hours of good, sloppy and random play. On top is a new network of 128 and 128, and PPO for
10 million decisions, once with the summary frozen and once as a start that goes on learning. For comparison, the same
network that starts from nothing. One training each.

## Result

New rooms cleared after so many decisions:

| Start | 1M | 2M | 3M | 5M | 10M | 90% after | Caves | Levels |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All 440 numbers and the normal network, from zero | 66% | 80% | 85% | 92% | 92% | 5M | 58% | 16 |
| JEPA, frozen | 66% | 76% | 82% | 83% | 86% | never | 50% | 15 |
| JEPA, goes on learning | 60% | 78% | 81% | 87% | 91% | 8M | 53% | 16 |
| The same network from nothing | 35% | 59% | 72% | 75% | 87% | never | 48% | 16 |
| For comparison: a frozen summary that learned to decide (0135) | 86% | 89% | 90% | 92% | 93% | 3M | 58% | 16 |

- **It does teach something:** as a start it brings the same network to 87% after 5 million decisions instead of 10.
- **The 440 numbers do that job better.** They already say what a square does, so there is little left to learn about seeing.
- **Frozen, it stops at what it can see.** A network that only copies the trained AI on top of it gets to 84% and 85%, and
  learning by itself to 86%. Only 38% of the spikes can still be read out of it.

### Is it too sure of itself?

Played by its odds, 6 tries on each of 176 rooms. "Sure" is 99% or more for one button. New ground is the share of
squares on a later try that the first one did not come near.

| After 3 million decisions | Finishes | Sure | New ground |
|---|---:|---:|---:|
| JEPA, frozen | 76% | 48% | 4.6% |
| JEPA, goes on learning | 78% | 32% | 6.5% |
| The same network from nothing | 64% | 34% | 8.7% |

The frozen one gets sure of itself sooner and tries less, although it plays no better. That is not what stops it, though:
copying needs no trying and ends at the same place.

## Decision

- No JEPA in the room AI for now. It is worth another look when an AI has to learn from something that cannot be put into
  words by hand, such as pictures.
- The JEPA on nothing but random play was not trained, because this one did not win.

Logs, scripts and brains: `runs/0136_jepa_backbone` (not committed). Exact numbers: [`config.toml`](config.toml).
