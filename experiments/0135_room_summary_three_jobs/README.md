# 0135: one small summary of the level, learned from good, sloppy and random play

Status: **complete; not kept**, no frozen summary beats the trained AI  
Date: 2026-12-30  
Game: `main` @ `154dd08f` (its room gym, `tools/room_gym`). This repo: `neat` @ `a3c615c`

## Question

The AI for random rooms sees 440 numbers. Can a summary of 32 numbers take the place of the 429 that are about the
level, so that it stays frozen when a new network or a new kind of input comes on top?

## What came before

Tried on the same day with 10 hours of play by the trained AI, each frozen, with a small network on top that copies
the trained AI:

| Summary | New rooms | Caves | Our 16 levels |
|---|---:|---:|---:|
| None, all 440 numbers (the trained AI itself) | 95% | 60% | 16 |
| Learned to decide, together with the network on top | 94% | 63% | 16 |
| Autoencoder | 90% | 58% | 11 |
| JEPA: guesses its own next summary from the button | 57% | 42% | 10 |
| The same, and guesses whether it will be dead or done, with more deaths | 79% | 44% | 13 |

The plain JEPA forgot the spikes. The runs stopped at a death, so no example had one in it, and nothing ever came
after a spike.

## Hypothesis

A summary with three jobs keeps what matters and stays useful for more than one network: decide like the trained AI,
guess its own next summary (a JEPA), and guess whether it will be dead, done, and how many points are still to come.
It needs play in which things go wrong, and the rare views often enough.

## Rules, written down before the result

- Frozen, with a new network of 128 and 128 on top that learns from zero with PPO, it has to beat **95% of new rooms
  and 60% of the caves**, which is what the trained AI does (`runs/room_gym/players-button`). Otherwise it is not kept.
- Two summaries for comparison, from the same play: one without deciding ("guess"), and one that only learns to
  decide ("decide").

Added after the first result: the same with 128 numbers; a summary that keeps learning instead of staying frozen; the
random agents and the sorting one at a time; and, because the sorting turned out to hurt, the main test again without it.

## Setup

1. **Play:** 28 hours in random rooms, a third each by the trained AI (`players-button`), by the same AI with short
   bursts of random presses, and by agents that only press at random. Together 7,121 deaths and 8,574 finishes. A
   death counts as something that happens, so the summary has to guess it.
2. **Sorted by view:** the 1.5 million moments show 169,571 different views of the 49 squares around him, and the most
   common one comes back 110,319 times. Every view gets the same chance, and then one of its moments is picked. One
   example in three ends in a death or at the exit soon after.
3. **The summary:** from a window of 20 by 17 squares and the way to the exit to 32 numbers. The 11 numbers about
   himself go past it.
4. **Two tests:** a small network on top that copies the trained AI, and a new one that learns from zero with PPO while
   the summary stays frozen. Both play 900 new rooms, 400 caves and the 16 levels.

Exact numbers are in [`config.toml`](config.toml).

## Result

**Not kept.** No frozen summary reaches 95% of new rooms and 60% of the caves.

| Frozen, with a new network on top that learned from zero | New rooms | Caves | Our 16 levels |
|---|---:|---:|---:|
| To beat: the trained AI, all 440 numbers | **95%** | **60%** | 16 |
| Three jobs | 89% | 54% | 16 |
| Three jobs, not sorted by view | 93% | 56% | 16 |
| Only decide | 92% | 57% | 16 |
| Only decide, not sorted by view | 93% | 58% | 16 |
| Only guess (a JEPA), 6 million decisions instead of 10 | 74% | 44% | 13 |
| For comparison: all 440 numbers, from zero for just as long | 92% | 58% | 16 |

- **A JEPA needs play in which things go wrong.** With the same 28 hours, a third of it random and a third sloppy, the
  network that copies on top of it clears 84% of new rooms. With only the trained AI's play it is 56%.
- **Sorting by view makes it worse:** 75% and 77% with it, 84% and 85% without. 85% of the examples picked that way are places
  seen three times or less, and the summary hardly practises the ones where the AI spends its time.
- **Guessing adds nothing to deciding.** The summary that only learned to decide plays as well or better, and with 32
  numbers it also remembers more of the spikes, cards and pads.
- **More numbers remember more, but do not play better.** Out of 128 numbers, 75% to 79% of the spikes can still be read,
  and out of 32 it is 46% to 61%. The new network on top does a little worse with 128 (87% and 90%).
- **32 numbers do as well as 440** after the same training. They are just not better.
- Not frozen, and going on from the copy, the summary with three jobs gets to 93% and 62%.

All numbers: [`results.md`](results.md).

## Decision

- The AI keeps its 440 inputs, and nothing gets frozen.
- A new input does not need a frozen part either. It goes last in the list, counts for nothing at first, and the AI goes on
  from what it already knows. Tried before with the way each bounce pad pushes: back at 94% of new rooms after a million decisions.
- Next come the points it learns for.
