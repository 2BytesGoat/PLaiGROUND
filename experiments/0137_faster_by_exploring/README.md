# 0137: finishing faster, by other points and by learning from his own best tries

Status: **complete**, learning from his best tries is kept, other points are not  
Date: 2026-12-30  
Game: `main` @ `481ec0b9` (its room gym, `tools/room_gym`). This repo: `neat` @ `3f6dde3`

## Question

The trained room AI (`players-button`) finishes our 16 levels, but on six of them a good player is clearly faster. Does he
get faster when time counts for more, or when he tries other ways and learns from the best ones?

## What was wrong

- **Time hardly counted.** By his points, finishing a second faster is worth as much as a 12% lower risk of dying: a
  whole run is worth 5 to 6 points, a second 0.7, and dying halfway costs 5 to 6.
- **He is not slow, he takes a longer way.** On 1-5, 1-6, 1-7, 1-10, 1-11 and 1-16 his way is 24% to 54% longer than the
  player's best run. He goes around spikes and waits for crumbling blocks to break.
- **He never tries another way.** In 85 tries by his own odds, which is how he explores in training, he never found a way
  that is 10% faster on 1-5, 1-7, 1-10, 1-11 or 1-16.

## Setup

Everything goes on from `players-button` with PPO for 4 million decisions, one training each. Then every one plays 900 new
rooms, 400 caves and the 16 levels, and each room until he is through, at most 30 seconds, with one second lost for every death.

1. **Other points:** a second costs 5 or 10 times as much; or dying costs what it costs a player, starting over.
2. **Exploring:** 3,000 random rooms 48 times each and the levels 512 times, half of the tries with evened out odds (3 times)
   and half with short bursts of random presses. He keeps his best run where it is at least 7% faster than how he usually
   plays, or where he usually fails: 1,314 rooms, 73,353 moments. 7 minutes on the PC.
3. **Learning from those:** next to the points, 512 of these moments in every step, pulled towards what he pressed (0.3).

## Result

| Going on from the trained AI | New rooms, first try | Time of a clean run | Until he is through | Levels in gold time | All 16 |
|---|---:|---:|---:|---:|---:|
| Before | 94.7% | 100% | 5.38 s | 13 | 64.1 s |
| The points of today | 94.3% | 101% | 5.46 s | 11 | 73.4 s |
| A second costs 5 times as much | 93.8% | 98% | 5.40 s | 14 | 62.4 s |
| A second costs 10 times as much | 91.4% | 98% | 5.56 s | 13 | 61.7 s |
| Dying means starting over | 93.3% | 99% | 5.42 s | 13 | 61.6 s |
| Starting over, and 5 times as much | 92.7% | 99% | 5.55 s | 13 | 63.9 s |
| **His best tries, points of today** | **94.6%** | **98%** | **5.18 s** | **16** | **60.9 s** |
| The same, pulled 3 times as hard | 95.2% | 99% | 5.16 s | 15 | 63.1 s |
| His best tries, a second costs 5 times as much | 94.2% | 98% | 5.29 s | 16 | 60.6 s |
| The same, pulled 3 times as hard | 93.7% | 98% | 5.26 s | 15 | 55.1 s for 15 |

- **Points alone hardly help,** because they cannot reward a way he never tries. 1-5, 1-7 and 1-10 stayed the same.
- **His best tries change the levels:** 1-5 from 3.83 s to 2.23 s (the player's best: 3.00 s), 1-6 from 4.48 s to 3.30 s,
  1-11 from 4.58 s to 3.85 s, and 1-7 from 6.78 s to 6.20 s. 1-13 got slower, from 4.72 s to 5.65 s.
- **On new rooms it is a small gain, but more than luck:** 1.5% faster than before (0.5% to 2.6%), and through the door 0.19 s
  sooner (0.01 to 0.38). Against the training without his best tries it is 2.4% and 0.28 s.
- In the real game the kept one finishes all 16 on the first try, all in gold time, in 60.9 s.

### Trying more than once on a new map

Without any training, the best of several tries on 300 new rooms:

| Best of | Finished | Time |
|---|---:|---:|
| 1 | 93% | 100% |
| 4 | 97% | 97% |
| 16 | 99% | 94% |
| 64 | 99% | 92% |

So on a map he has never seen, trying again finds more than all of this training gives him.

## Decision

- Kept: his best tries with the points of today, as `runs/room_gym/from-his-best-tries`.
- Next: a DQN that learns from every try, good or bad, and explores more on maps it hardly knows.

Logs, scripts and brains: `runs/0137_faster_by_exploring` (not committed). Exact numbers: [`config.toml`](config.toml).
