# Results of 0135

All from 2026-12-30, with the game at `main` @ `154dd08f` and this repo at `neat` @ `a3c615c`, both without changes. New
rooms are 900 that no AI practised, the caves are 400, and the levels are the game's 16. One training each, except where it says try 2. A difference of 1 or 2 points means nothing.

The tables are written by `scripts/make_results.py` from the logs, both in `runs/0135_room_summary_three_jobs` (not
committed).

## On top of it, a network that copied the trained AI

| What the summary learned | Numbers | Play it learned from | Sorted by view | Try | New rooms | Caves | Levels |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| decide, guess and points | 32 | good, sloppy, random | yes | 1 | 90% | 59% | 16 |
| decide, guess and points | 128 | good, sloppy, random | yes | 1 | 91% | 60% | 16 |
| decide, guess and points | 32 | good, sloppy, random | no | 1 | 94% | 62% | 16 |
| only decide | 32 | good, sloppy, random | yes | 1 | 92% | 62% | 16 |
| only decide | 128 | good, sloppy, random | yes | 1 | 93% | 62% | 16 |
| only decide | 32 | good, sloppy, random | no | 1 | 95% | 62% | 16 |
| guess and points (JEPA) | 32 | good, sloppy, random | yes | 1 | 75% | 49% | 16 |
| guess and points (JEPA) | 32 | good, sloppy, random | yes | 2 | 77% | 49% | 16 |
| guess and points (JEPA) | 32 | good, sloppy, random | no | 1 | 84% | 54% | 16 |
| guess and points (JEPA) | 32 | good, sloppy, random | no | 2 | 85% | 52% | 15 |
| guess and points (JEPA) | 32 | good only | yes | 1 | 55% | 46% | 14 |
| guess and points (JEPA) | 32 | good only | no | 1 | 56% | 43% | 15 |

## On top of it, a new network that learned from zero with PPO

| What the summary learned | Numbers | Sorted by view | New rooms after 1M | 3M | 5M | At the end | Caves | Pads | Levels |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| decide, guess and points | 32 | yes | 81% | 86% | 88% | 89% (10M) | 54% | 72% | 16 |
| decide, guess and points | 128 | yes | 78% | 86% | 84% | 87% (10M) | 50% | 68% | 16 |
| decide, guess and points | 32 | no | 85% | 90% | 91% | 93% (10M) | 56% | 78% | 16 |
| only decide | 32 | yes | 85% | 89% | 91% | 92% (10M) | 57% | 76% | 16 |
| only decide | 128 | yes | 84% | 88% | 90% | 90% (10M) | 58% | 74% | 16 |
| only decide | 32 | no | 86% | 90% | 92% | 93% (10M) | 58% | 74% | 16 |
| guess and points (JEPA) | 32 | yes | 50% | 68% | 73% | 74% (6M) | 44% | 68% | 13 |
| decide, guess and points; not frozen, and going on from the copy | 32 | yes | 80% | 85% | 86% | 93% (10M) | 62% | 82% | 16 |

## What can still be read out of it

| What the summary learned | Numbers | Play it learned from | Sorted by view | Try | Walls | Spikes | Cards | Pads |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| only decide | 32 | good, sloppy, random | yes | 1 | 92% | 61% | 11% | 24% |
| only decide | 32 | good, sloppy, random | no | 1 | 93% | 61% | 13% | 30% |
| only decide | 128 | good, sloppy, random | yes | 1 | 97% | 79% | 27% | 41% |
| guess and points (JEPA) | 32 | good, sloppy, random | yes | 1 | 88% | 36% | 5% | 7% |
| guess and points (JEPA) | 32 | good only | yes | 1 | 87% | 30% | 5% | 7% |
| guess and points (JEPA) | 32 | good only | no | 1 | 87% | 29% | 2% | 2% |
| guess and points (JEPA) | 32 | good, sloppy, random | yes | 2 | 87% | 39% | 5% | 9% |
| guess and points (JEPA) | 32 | good, sloppy, random | no | 1 | 89% | 38% | 5% | 4% |
| guess and points (JEPA) | 32 | good, sloppy, random | no | 2 | 88% | 38% | 5% | 7% |
| decide, guess and points | 32 | good, sloppy, random | yes | 1 | 90% | 46% | 9% | 15% |
| decide, guess and points | 32 | good, sloppy, random | no | 1 | 90% | 49% | 8% | 13% |
| decide, guess and points | 128 | good, sloppy, random | yes | 1 | 96% | 75% | 30% | 37% |

The trained AI itself, with all 440 numbers: 95% of new rooms, 60% of caves, 16 levels. All 440 numbers and the normal
network from zero with PPO, also for 10 million decisions: 92%, 58%, 16 levels.

## Why sorting by view hurts

There are 169,571 different views in 1.5 million moments, and 67% of them were seen only once.

| How two thirds of the examples are picked (the rest ends soon after, in both) | From views seen 3 times or less | From views seen over 100 times |
|---|---:|---:|
| Every moment has the same chance | 12% | 66% |
| Every view has the same chance | 85% | 1% |

The trained AI spends 67% of its own time in views seen over 100 times. Sorted by view, the summary hardly practises
the places where it will be used. A milder sorting, in between the two, is not tried.
