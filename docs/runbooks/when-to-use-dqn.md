# When to use a DQN, and when not

Status: active  
Last updated: 2026-12-30

It felt like the right idea, and for some jobs it is. This is what 15 trainings in random rooms
([`0138`](../../experiments/0138_dqn_for_rooms/README.md)) and the level experts of October say.

**The difference in one line:** PPO learns *which* button to press. A DQN learns *how much each button is worth*, and then takes the
better one.

## Use it when

| When | Why | What we saw |
|---|---|---|
| It plays the same few maps again and again | It can learn exactly what each moment there is worth | All 16 levels in gold time after 8 minutes from zero. In October it made the level experts for 1-1 to 1-10 |
| It should learn from play that is not its own | It learns from any run, old or new, good or bad | 78% of new rooms after a minute of studying recorded tries, before it had played once |
| It should search | It may play as boldly as you like, and still learns from it | It found the short ways on 1-7 and 1-10, which no PPO had |
| Playing is slow and learning is quick | Every moment is used many times | Not our case: the gym plays 35,000 decisions a second |

## Do not use it when

| When | Why | What we saw |
|---|---|---|
| It has to play maps it has never seen | In most moments both buttons are worth almost the same (more than half a point apart in 18% of them), so a small mistake turns the choice around | 83% to 93% of new rooms, and the trained PPO 95% |
| It only sees a part of the map | Two places look alike and end differently, and it hopes for the better ending | It expected 5.8 points on new rooms and got 5.0 |
| You want to go on from a PPO | The PPO knows its choices, not what they are worth | Starting a DQN from one broke it in October (`0133`) |
| You need the same quality every time | Its favourite button flips easily | Two trainings of the same version: 93% and 88% |

## Before you try to improve it

These did not help on new rooms, alone or together: replaying what surprised it, replaying its best runs, replaying only the decisions
that led to a better way, showing it only the right button, telling it which map it is or how well it knows it, and exploring more on
maps it hardly knows.

## The two together

Let the DQN search and the PPO play. Or better, let one PPO do both: a few bold dragons, and its own best run on every map to practise while
it plays. That beat the two together ([`0139`](../../experiments/0139_one_training/README.md)).
Not tried yet: a DQN with much more practice than 10 million decisions, a bigger network, or a memory. If one of those comes, start
from here.
