# 0138: Double DQN for the room AI

Status: **complete; not kept as the player**, but its best runs made the PPO the best AI so far  
Date: 2026-12-30  
Game: `main` @ `e6b88cc7` (its room gym, `tools/room_gym`). This repo: `neat` @ `0759de4`  
Parent: [`0137`](../0137_faster_by_exploring/README.md). When to use a DQN and when not: [`when-to-use-dqn.md`](../../docs/runbooks/when-to-use-dqn.md)

## Question

A DQN learns from every try, good or bad, and it can explore as boldly as we like. Does it make a faster room AI than PPO?

## Rule, written down before the result

It wins if on new rooms it is through the door sooner than the best AI of that evening (5.18 s, tries included) with at least 94% on
the first try.

## Setup

Double DQN with the same 440 inputs, points and rooms as the PPO: two layers of 512, a memory for all 10 million moments, returns over 5
decisions that stop where it pressed at random. "Bold" runs even out its choices or press at random in short bursts. By map
means: every run on a new map is bold, every second one after 6 tries, and never fewer than 15 in 100. 10 million decisions
from zero, 8 minutes each on the PC. "And" is a second training with other luck.

## Result

| PPO, for as long | missing |
| | New rooms, first try | Until it is through | Levels finished | In gold time | All 16 |
|---|---:|---:|---:|---:|---:|
| Bold by map | 93% and 88% | 5.5 s and 5.8 s | 15 and 16 | 12 and 14 | - and 67.0 s |
| Calmer over time, the same on every map | 90% and 91% | 5.8 s and 5.7 s | 14 and 15 | 11 and 10 | - and - |
| Equally bold on every map | 90% | 5.9 s | 15 | 9 | - |
| By map, and calmer with experience | 91% | 5.8 s | 15 | 12 | - |
| Starts from 78,000 recorded tries | 90% | 5.7 s | 15 | 14 | - |
| What surprised it comes back more often | 91% | 5.8 s | 15 | 13 | - |
| Its best run on every map comes back more often | 89% | 5.6 s | 16 | 16 | 58.4 s |
| Both of those | 83% | 6.3 s | 16 | 13 | 64.4 s |
| Best runs, and it is told which map it is | 92% | 5.5 s | 16 | 14 | 62.4 s |
| Best runs, and it is told how well it knows the map | 90% | 5.8 s | 16 | 16 | 58.7 s |
| Only the decisions that led to a better way | 91% and 85% | 6.3 s and 6.9 s | 14 and 16 | 10 and 10 | - and 83.8 s |
| On its best runs only which button | 84% | 7.0 s | 16 | 15 | 60.0 s |
| PPO, for as long | 92% | 6.1 s | 15 | 11 | - |
| The trained PPO, taught by the DQNs' best runs | 95% | 5.1 s | 16 | 16 | 55.2 s |

- **It does not win on new rooms.** The best version gets 92%, and two trainings of the same version can lie 5 points apart.
- **Exploring by map or calming down over time makes no difference there:** both average 90.5% over two trainings.
- **No change to its memory helped on new rooms, and most hurt.** Keeping its best runs made it hope for too much: 5.8 points on new rooms, and it
  gets 5.0. On the levels it practised its hopes are right (5.3 and 5.4).
- **On our levels it is very good.** With its best runs kept it has all 16 in gold time after 8 minutes, and it found the way on
  1-7 and 1-10 that no other AI had found.
- **As a scout it made the best AI so far.** Three of these DQNs tried our levels 38,400 times in 2 minutes. The trained PPO learned their
  fastest runs in 4 million decisions: 55.2 s for all 16, faster than a good player's best on 15 of them and as fast on 1-1, and as
  good as before on new rooms. It is kept as `runs/room_gym/taught-by-scouts`.

Not tried: more than 10 million decisions, a bigger network, or a memory of what happened before.

Logs, scripts and brains: `runs/0138_dqn_for_rooms` (not committed).
