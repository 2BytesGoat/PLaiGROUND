# 0139: one training that explores and learns from its own best runs

Status: **kept, the best room AI so far.** It repeated, and the game's `tools/room_gym/train.py` trains this way now  
Date: 2026-12-30 to 31  
Game: `main` @ `27092351` (its room gym, `tools/room_gym`). This repo: `neat` @ `f92669b`  
Parents: [`0137`](../0137_faster_by_exploring/README.md), [`0138`](../0138_dqn_for_rooms/README.md)

## Question

The best AI so far came out of a chain: 74 million decisions of PPO in several steps, three DQNs that look for the fastest runs,
and the PPO that learns those. Can one AI do all of that by itself, in one training from zero?

## How it works

It is PPO as always, with two additions, close to [Self-Imitation Learning](https://arxiv.org/abs/1806.05635):

1. **One dragon in four is bold.** It evens out the odds of its choices 2 to 4 times, or presses at random in short bursts. The points do not
   count for it, it only looks for other ways.
2. **The best run on every map is kept,** from any dragon, with everything it saw and pressed. In every step he also practises 512 moments from those
   runs: which button was pressed there (cross-entropy, weight 0.3). Only from maps where that run is at least 3% faster than how he usually plays them, or
   where he usually fails, and 30% of the moments from our 16 levels.

Where he already presses the same nothing happens, so the decisions that lead to a better way count the most.

## Rules, written down before the result

- Short, 10 million decisions: clearly faster on our levels than the same training without the two additions, and as good in new rooms.
- Long, 60 million decisions: 55.2 s on our levels and 95% of new rooms, as the chain.

## Result

| From zero | Decisions | New rooms, first try | Until he is through | Levels finished | In gold time | All 16 |
|---|---:|---:|---:|---:|---:|---:|
| Without the two additions | 10M | 91.7% | 6.06 s | 15 | 11 | misses 1-15 |
| **One training** | 10M | 90.1% | 5.80 s | 16 | 16 | 56.3 s |
| The same, other luck | 10M | 90.6% | 5.83 s | 16 | 15 | 59.6 s |
| Built into the game's `train.py` | 10M | 89.9% | 5.84 s | 16 | 16 | 56.0 s |
| **One training, long** | 60M | **95.8%** | **4.86 s** | **16** | **16** | **54.0 s** |
| **The same, other luck** | 60M | **95.4%** | **4.93 s** | **16** | **16** | **53.8 s** |
| **Built into the game's `train.py`** | 60M | **95.7%** | **4.86 s** | **16** | **16** | **53.9 s** |
| For comparison: the chain (`taught-by-scouts`) | 74M and three DQNs | 94.7% | 5.14 s | 16 | 16 | 55.2 s |

- **The long one beats the chain everywhere,** after 35 minutes on the PC. In new rooms it is 4.4% faster (3.4% to 5.3%) and through the door 0.27 s
  sooner (0.12 to 0.43). Its 95.8% on the first try could still be luck.
- **It repeated, twice.** In new rooms the second long one is 3.4% faster than the chain (2.5% to 4.5%) and through the door 0.21 s sooner (0.03 to 0.38), the
  third one 4.4% (3.4% to 5.5%) and 0.28 s (0.12 to 0.44).
- **All three beat a good player's best on 15 of the 16 levels** and are just as fast on 1-1: 53.8 s to 54.0 s against 61.7 s. In the real game all 16 are done on the first try, in the
  same times.
- The long one had 24,000 random rooms to practise in, the short ones 6,000.

## Checkpoints

The game has no luck in it, so every map has a run that nobody can beat. A checkpoint is a square with the speed and the jump he has there. The fastest way
to each is kept, new tries go on from there, and a faster way to one is put in front of the best way from there to the exit.

- **As a search of its own it is very good:** 55.2 s became 54.2 s in 6 minutes on a MacBook, starting from the chain's AI.
- **Inside the training it did not help:** 58.6 s and 15 in gold time, and 14 when the bold dragons spend 60% of their time on our levels.
- It stays close to the way it starts from. On 1-16 the training found another way, 3.83 s, and the search stayed at 4.30 s.

So it fits at the end, as a finishing touch, and not in the training.

## Decision

- Kept as `runs/room_gym/one-training`, and the other two as `one-training-2` and `one-training-3`.
- The game's own `tools/room_gym/train.py` trains this way now (game `main` @ `fd7ea09a`), with one command: `--inputs mix --levels
  --players-button --games 16 --steps 16 --decisions 60e6 --out <folder>`. With `--bold 0` it is PPO alone and still makes exactly the AI it made before,
  every weight the same. It keeps the state of the game for every moment of a best run and builds what he saw from that, so any list of inputs works.

Logs, scripts and brains: `runs/0139_one_training` (not committed). Exact numbers: [`config.toml`](config.toml).
