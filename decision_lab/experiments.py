"""The experiments behind the README. Every number is written to results/*.json with its settings."""
import json
import math
import random
import statistics
from pathlib import Path

from decision_lab import learning, planning, world

ROOT = Path(__file__).resolve().parent.parent
SEEDS = range(1, 21)
SLIPS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]


def _cells(path):
    return [[x + 1, y + 1] for x, y in path]  # 1-based, like the configs


def _finite(x):
    return None if x is None or math.isinf(x) else round(x, 4)


def _plan(mdp, epsilon=0.001):
    U, deltas = planning.value_iteration(mdp, epsilon=epsilon)
    return U, planning.best_policy(mdp, U), deltas


TIGHT = 1e-9  # the original stopping rule stops too early at gamma 0.1 (see tolerance())


# 1- Check: exact expected steps against sampling, original world
def check():
    m = world.load(ROOT / "configs/world.json")
    _, policy, deltas = _plan(m)
    rng = random.Random(1)
    runs = [planning.simulate(m, policy, rng) for _ in range(10_000)]
    shortest = len(planning.route(m, policy)) - 1
    return {"world": "world.json", "shortest_route": shortest, "p_success": m.noise.success,
            "exact_expected_steps": round(planning.expected_steps(m, policy), 4), "theory": round(shortest / m.noise.success, 4),
            "simulated_mean": round(statistics.mean(runs), 4), "simulated_runs": len(runs), "seed": 1,
            "simulated_sd": round(statistics.stdev(runs), 4), "min": min(runs), "max": max(runs),
            "histogram": {str(k): runs.count(k) for k in range(min(runs), max(runs) + 1)},
            "sweeps": len(deltas), "deltas": [round(d, 6) for d in deltas]}


# 2- Uncertainty: a planner that knows the slip rate against one that assumes none, shortcut world
def uncertainty():
    base = world.load(ROOT / "configs/cliff.json")
    _, naive, _ = _plan(base)
    rows = []
    for slip in SLIPS:
        m = base.with_(noise=world.Noise.slippery(slip))
        _, aware, _ = _plan(m)
        rows.append({"slip": slip,
                     "aware": {"route": _cells(planning.route(m, aware)), "expected_steps": _finite(planning.expected_steps(m, aware)),
                               "pit_probability": round(planning.pit_probability(m, aware), 4)},
                     "naive": {"route": _cells(planning.route(m, naive)), "expected_steps": _finite(planning.expected_steps(m, naive)),
                               "pit_probability": round(planning.pit_probability(m, naive), 4)}})
    return {"world": "cliff.json", "noise": "moves as intended with 1 - slip, otherwise slides to either side",
            "naive": "value iteration on the same world with no slips, then run in the slippery world", "rows": rows}


# 2b- The price of a wrong model: expected reward lost by the planner that ignores slips, one number per slip rate
PRICE_SLIPS = [round(0.025 * k, 3) for k in range(17)]  # 0 to 0.4


def price():
    base = world.load(ROOT / "configs/cliff.json")
    _, naive, _ = _plan(base)
    rows = []
    for slip in PRICE_SLIPS:
        m = base.with_(noise=world.Noise.slippery(slip))
        _, aware, _ = _plan(m)
        ra, rn = planning.expected_return(m, aware), planning.expected_return(m, naive)
        da, dn = planning.expected_return(m, aware, m.gamma), planning.expected_return(m, naive, m.gamma)
        rows.append({"slip": slip, "aware_return": _finite(ra), "naive_return": _finite(rn), "price": _finite(ra - rn),
                     "aware_discounted": round(da, 4), "naive_discounted": round(dn, 4), "price_discounted": round(da - dn, 4),
                     "aware_steps": _finite(planning.expected_steps(m, aware)), "naive_steps": _finite(planning.expected_steps(m, naive))})
    return {"world": "cliff.json", "reward": "-1 per move, -100 per pit visit (the agent goes on), +100 at the goal",
            "price": "expected undiscounted reward of the planner that knows the slip rate minus that of the one that assumes none",
            "price_discounted": "the same with gamma 0.9, the quantity both planners maximise", "rows": rows}


# 3- Learning: the six original settings, 20 seeds each, against the planner
def _learning_setting(base, p, gamma, episodes=200):
    m = base.with_(gamma=gamma, noise=world.Noise(success=p, stay=round(1 - p, 10)))
    _, opt, _ = _plan(m, TIGHT)
    best, best_pit = planning.expected_steps(m, opt), planning.pit_probability(m, opt)
    at_best = lambda pol, e: abs(e - best) < 1e-6 and abs(planning.pit_probability(m, pol) - best_pit) < 1e-9  # noqa: E731
    first_reach, first_best, exp_best, stopped, curve = [], [], [], [], {}
    for seed in SEEDS:
        stopped.append(learning.train(m, random.Random(seed))["solved_at"])  # the original stopping rule
        # without the stopping rule: the greedy policy measured after every episode
        agent, used, reach, top, top_exp = learning.QLearningAgent(m, random.Random(seed)), 0, None, None, None
        for ep in range(1, episodes + 1):
            agent.episode = ep
            used += learning.run_trial(agent, m)[0]
            pol = agent.policy()
            e = planning.expected_steps(m, pol)
            good = at_best(pol, e)
            curve.setdefault(ep, []).append((e, good))
            if reach is None and not math.isinf(e):
                reach = ep
            if top is None and good:
                top, top_exp = ep, used
        first_reach.append(reach)
        first_best.append(top)
        exp_best.append(top_exp)
    hit = [x for x in first_best if x is not None]
    return {"p_success": p, "gamma": gamma, "seeds": len(SEEDS), "episodes": episodes,
            "best_expected_steps": _finite(best),
            "reached_best": len(hit), "episodes_to_best_median": statistics.median(hit) if hit else None, "episodes_to_best_iqr": _iqr(hit),
            "experience_to_best_median": statistics.median([x for x in exp_best if x is not None]) if hit else None,
            "episodes_to_reach_median": statistics.median([x for x in first_reach if x is not None]) if any(first_reach) else None,
            "original_stop_median": statistics.median([s for s in stopped if s is not None] or [0]),
            "curve": [{"episode": ep, "reaching": sum(not math.isinf(e) for e, _ in vals),
                       "at_best": sum(g for _, g in vals)} for ep, vals in sorted(curve.items())]}


def _iqr(xs):
    if len(xs) < 2:
        return [xs[0], xs[0]] if xs else None
    q = statistics.quantiles(xs, n=4)
    return [q[0], q[2]]


def learning_runs():
    base = world.load(ROOT / "configs/world.json")
    return {"world": "world.json", "agent": "Q-learning, GLIE exploration with R+ = 10, alpha(n) = 60 / (59 + n), goal value stored",
            "best": "same expected steps and pit chance as value iteration with epsilon 1e-9 for the same p and gamma",
            "original_stop": "greedy route reaches the goal with every move succeeding, checked every 50 episodes and every episode after 100",
            "settings": [_learning_setting(base, p, g) for p in (1.0, 0.8) for g in (0.1, 0.5, 0.9)]}


# 4- The planner's stopping rule at gamma 0.1
def tolerance():
    m = world.load(ROOT / "configs/world.json").with_(gamma=0.1)
    rows = []
    for eps in (1e-3, 1e-6, 1e-9):
        U, policy, deltas = _plan(m, eps)
        rows.append({"epsilon": eps, "sweeps": len(deltas), "route": len(planning.route(m, policy)) - 1,
                     "expected_steps": _finite(planning.expected_steps(m, policy))})
    return {"world": "world.json", "gamma": 0.1, "rule": "stop when the largest change <= epsilon (1 - gamma) / gamma", "rows": rows}


# 5- The agent fix: the original update against the one that stores the goal's value
def agent_fix():
    m = world.load(ROOT / "configs/world.json")
    out = {}
    for name, tv in (("original", False), ("fixed", True)):
        runs = [learning.train(m, random.Random(seed), terminal_value=tv) for seed in SEEDS]
        ends = [planning.expected_steps(m, r["policy"]) for r in runs]
        out[name] = {"solved": sum(r["solved_at"] is not None for r in runs),
                     "episodes_median": statistics.median([r["solved_at"] for r in runs if r["solved_at"]] or [0]),
                     "experience_median": statistics.median(r["experience"] for r in runs),
                     "final_expected_steps_median": _finite(statistics.median(ends)),
                     "final_optimal": sum(abs(e - 22.5) < 1e-6 for e in ends)}
    return {"world": "world.json", "p_success": 0.8, "gamma": 0.9, "seeds": len(SEEDS), **out}


# 6- The world itself, for the browser lab
def lab_world():
    m = world.load(ROOT / "configs/world.json")
    U, policy, _ = _plan(m)
    return {"rows": m.rows, "cols": m.cols, "start": [m.start[0], m.start[1]], "goal": [m.goal[0], m.goal[1]],
            "walls": sorted([x, y] for x, y in m.walls), "pits": [[x, y, pen] for (x, y), pen in sorted(m.pits.items())],
            "step_reward": m.step_reward, "goal_reward": m.goal_reward, "gamma": m.gamma,
            "noise": {"success": m.noise.success, "slip_right": m.noise.slip_right, "slip_left": m.noise.slip_left, "stay": m.noise.stay},
            "values": {f"{x},{y}": round(U[(x, y)], 6) for x, y in sorted(m.states)},
            "policy": {f"{x},{y}": world.NAMES[a] for (x, y), a in sorted(policy.items())}, "zero_based": True}


def run_all(out=ROOT / "results"):
    out.mkdir(exist_ok=True)
    done = {}
    for name, fn in (("check", check), ("uncertainty", uncertainty), ("price", price), ("learning", learning_runs), ("tolerance", tolerance),
                     ("agent_fix", agent_fix), ("lab_world", lab_world)):
        data = fn()
        (out / f"{name}.json").write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        done[name] = data
    return done
