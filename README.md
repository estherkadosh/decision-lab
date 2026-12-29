# decision-lab: plan with a model, or learn without one

[![ci](https://github.com/estherkadosh/decision-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/estherkadosh/decision-lab/actions/workflows/ci.yml)

An agent has to cross a grid to a goal. Moves cost 1, some cells are pits, and a move can fail. There are two ways to choose:
**plan** with value iteration, which needs the full model of the world, or **learn** with Q-learning, which needs only experience.
This repository measures what each choice costs, and what happens when the model is wrong.

I wrote the value iteration and Q-learning code in Colab notebooks. Here it becomes a tested package with fixed seeds,
exact measures instead of eyeballed runs, and three experiments. Pure Python, no dependencies.

![Chance of a pit by slip rate](docs/risk.svg)

## Results

| Question | Answer (all numbers in `results/`) |
|---|---|
| Does the exact math match the simulation? | Yes. The planner's route is 18 moves and each move succeeds with p = 0.8, so the exact mean is 22.50 steps. 10,000 sampled runs give 22.53. |
| What does a wrong model cost? | On a shortcut beside a row of pits, a planner that assumes no slips steps on a pit 63% of the time at a 30% slip rate. A planner that knows the slip rate: 6%, for 8 more steps on average. |
| What does not knowing the model cost? | The learner needs a median of 36 episodes, about 3,700 moves of trial and error, before its route equals the planner's (p = 0.8, γ = 0.9, 20 seeds). The planner needs no moves, but it needs the model. |
| Does the discount matter? | Yes. With γ = 0.9 the learner finds the best route in a median of 36 episodes, with γ = 0.5 in 51, with γ = 0.1 in 69. |

### 1. The exact answer and the sampled one agree

![Histogram of steps to the goal](docs/check.svg)

Value iteration converges in 37 sweeps. The expected number of steps of any policy is solved exactly from the
transition model, so the experiments below compare policies without sampling noise. The 10,000 runs are a check on that.

![Value of every cell with the best move](docs/values.svg)

### 2. A wrong model walks into the pits

`configs/cliff.json` is a 6 by 10 world with eight pits along the shortest path. A slip slides the agent to one side.
Both planners use value iteration. One plans for the true slip rate, the other for a world with no slips.

| Slip rate | Knows the slip rate: steps / pit chance | Assumes no slips: steps / pit chance |
|---|---|---|
| 0% | 11.0 / 0% | 11.0 / 0% |
| 5% | 12.0 / 19% | 12.0 / 19% |
| 10% | 15.0 / 7% | 13.0 / 32% |
| 20% | 17.8 / 14% | 15.5 / 51% |
| 30% | 26.8 / 6% | 18.8 / 63% |

At 5% the detour is not worth it at this reward scale, so both take the same route. From 10% on, the informed planner moves one row away
from the pits and pays for it in steps.

![Routes of the two planners](docs/routes.svg)

### 2b. The price of a wrong model, as one number

`python -m decision_lab` also writes `results/price.json`: the expected reward of the planner that knows the slip rate minus
that of the planner that assumes none, solved exactly (−1 per move, −100 per pit visit, +100 at the goal, no discount).

| Slip rate | 0% | 5% | 7.5% | 10% | 20% | 30% | 40% |
|---|---|---|---|---|---|---|---|
| Price, reward points | 0 | -0 | 24 | 34 | 74 | 138 | 216 |

Up to 5% both take the shortcut and the price is zero. At 7.5% the informed planner switches to the detour and the price jumps
to 24 points; from there it grows by about 7 points per point of slip rate. Both planners maximise the reward
discounted by γ = 0.9, so at 5% the informed one keeps the shortcut although the detour would earn more without discounting.

### 3. Learning the route without the model

The six settings of my original runs: a move succeeds with p = 1 or 0.8 (otherwise the agent stays), discount γ = 0.1, 0.5 or 0.9.
20 seeds each, 200 episodes, the greedy policy measured exactly after every episode.

| p | γ | Seeds that found the best route | Median episodes (IQR) | Median moves of experience |
|---|---|---|---|---|
| 1.0 | 0.9 | 19 of 20 | 41 (39 to 46) | 3,342 |
| 1.0 | 0.5 | 20 of 20 | 49.5 (45 to 55) | 3,683 |
| 1.0 | 0.1 | 20 of 20 | 87 (80 to 95) | 6,120 |
| 0.8 | 0.9 | 20 of 20 | 36 (33 to 39) | 3,678 |
| 0.8 | 0.5 | 20 of 20 | 51 (45 to 57) | 4,679 |
| 0.8 | 0.1 | 20 of 20 | 69 (65 to 80) | 6,917 |

![Share of seeds with the best route by episode](docs/learning.svg)

## Two fixes to the original code

Both versions stay in the code, so the effect can be measured.

1. **The goal's reward never reached the Q-table.** The agent cleared its memory of the previous cell before storing the goal's value,
   so it learned only from the cost of each step. With the fix, the original stopping rule ends after a median of 50 episodes instead of 101,
   and 4,136 moves instead of 8,288 (p = 0.8, γ = 0.9, 20 seeds). `QLearningAgent(terminal_value=False)` runs the original.
2. **The planner stopped too early at γ = 0.1.** The rule "stop when the largest change ≤ ε(1 − γ)/γ" with ε = 0.001 ends after 5 sweeps,
   before the goal's value reaches the start, and the route never arrives. ε = 10⁻⁹ takes 11 sweeps and finds the 18-move route.
   The learning experiment uses the tighter value as its reference.

## Run it

```bash
pip install pytest ruff          # only for the tests
python -m decision_lab           # all experiments, about 3 minutes: writes results/*.json and docs/*.svg
python -m decision_lab plan configs/world.json
pytest -q && ruff check .
```

New worlds are JSON files like `configs/world.json`. Positions are 1-based, as in the original notebooks.

| File | What it holds |
|---|---|
| `decision_lab/world.py` | The grid world: rewards, moves, slips, config loading |
| `decision_lab/planning.py` | Value iteration, best policy, exact expected steps and pit chance |
| `decision_lab/learning.py` | The Q-learning agent with GLIE exploration, one episode, training |
| `decision_lab/experiments.py` | The experiments behind every number above |
| `decision_lab/charts.py` | The SVG charts, drawn from `results/` |

CI runs the tests and lint on every push and checks that the saved results still match the code.

## Limits

- Small worlds and tabular methods. Nothing here scales to large state spaces as written.
- Rewards and penalties are chosen, not estimated. A pit costs 100 and the agent goes on, as in the original worlds.
- The learner's "best route" means equal expected steps and pit chance to the planner's. The greedy route can drift after it is found:
  at episode 200, 17 to 20 of 20 seeds hold it, depending on the setting.
- 20 seeds per setting. The medians are stable, the tails are not.
- The exploration count `Ne` is accepted but unused, as in the original: exploration depends only on the episode number.
- At γ = 0.1 the goal's pull at the start is close to floating point precision. The route is right, the margin is small.

## Credit and licence

The grid conventions, the value iteration stopping rule and the Q-learning update follow
[aima-python](https://github.com/aimacode/aima-python) (MIT licence), the code for *Artificial Intelligence: A Modern Approach*.
The experiments, the exact measures, the shortcut world and the fixes are mine. MIT licence, see `LICENSE`.
