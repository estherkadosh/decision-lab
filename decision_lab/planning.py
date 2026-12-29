"""Planning with a known model: value iteration, and exact measures of a policy."""
from decision_lab.world import ACTIONS


# 1- Value iteration, as in my Colab code: in-place sweeps, stop at epsilon (1 - gamma) / gamma
def value_iteration(mdp, epsilon=0.001, max_sweeps=10_000):
    """Returns (utilities, largest change per sweep)."""
    U = {s: 0.0 for s in mdp.states}
    R, gamma, deltas = mdp.R, mdp.gamma, []
    limit = epsilon * (1 - gamma) / gamma if gamma < 1 else epsilon
    for _ in range(max_sweeps):
        delta = 0.0
        for s in sorted(mdp.states):
            old = U[s]
            if s in mdp.terminals:
                U[s] = R(s)
            else:
                U[s] = max(sum(p * (R(s1) + gamma * U[s1]) for p, s1 in mdp.T(s, a)) for a in ACTIONS)
            delta = max(delta, abs(U[s] - old))
        deltas.append(delta)
        if delta <= limit:
            return U, deltas
    raise RuntimeError("value iteration did not converge")


def q_value(mdp, U, s, a):
    return sum(p * (mdp.R(s1) + mdp.gamma * U[s1]) for p, s1 in mdp.T(s, a))


def best_policy(mdp, U):
    # ties go to the first action in ACTIONS, as with max() in the original
    return {s: None if s in mdp.terminals else max(ACTIONS, key=lambda a: q_value(mdp, U, s, a)) for s in mdp.states}


# 2- Exact measures of a fixed policy in a noisy world (no sampling)
def reachable(mdp, policy, start=None):
    """Cells the policy can visit from the start, counting every possible slip."""
    seen, todo = set(), [start or mdp.start]
    while todo:
        s = todo.pop()
        if s in seen:
            continue
        seen.add(s)
        if s not in mdp.terminals and policy.get(s) is not None:
            todo.extend(s1 for p, s1 in mdp.T(s, policy[s]) if p > 0)
    return seen


def _solve(mdp, policy, base, fixed, tol=1e-10, max_sweeps=200_000):
    """Iterates v(s) = base(s) + sum p(s'|s, policy(s)) v(s') over the reachable cells, with v fixed on some cells."""
    cells = sorted(reachable(mdp, policy))
    v = {s: fixed.get(s, 0.0) for s in mdp.states}
    for _ in range(max_sweeps):
        delta = 0.0
        for s in cells:
            if s in fixed:
                continue
            a = policy.get(s)
            if a is None:
                continue
            new = base(s) + sum(p * v[s1] for p, s1 in mdp.T(s, a))
            delta = max(delta, abs(new - v[s]))
            v[s] = new
        if delta < tol:
            return v
    return v


def expected_steps(mdp, policy, start=None):
    """Mean number of moves to the goal. Infinite if the policy cannot get there."""
    if not reaches(mdp, policy, noisy=True):
        return float("inf")
    v = _solve(mdp, policy, lambda s: 1.0, {g: 0.0 for g in mdp.terminals})
    return v[start or mdp.start]


def pit_probability(mdp, policy, start=None):
    """Chance of stepping on any pit at least once before the goal."""
    fixed = {g: 0.0 for g in mdp.terminals} | {p: 1.0 for p in mdp.pits}
    v = _solve(mdp, policy, lambda s: 0.0, fixed)
    return 0.0 if (start or mdp.start) in mdp.terminals else v[start or mdp.start]


def expected_return(mdp, policy, gamma=1.0, start=None):
    """Expected sum of rewards from the start (every step, every pit visit, the goal). gamma=1 is undiscounted."""
    if gamma == 1.0 and not reaches(mdp, policy, noisy=True):
        return float("-inf")
    cells = sorted(reachable(mdp, policy, start))
    v = {s: 0.0 for s in mdp.states}
    for _ in range(200_000):
        delta = 0.0
        for s in cells:
            if s in mdp.terminals or policy.get(s) is None:
                continue
            new = sum(p * (mdp.R(s1) + gamma * v[s1]) for p, s1 in mdp.T(s, policy[s]))
            delta = max(delta, abs(new - v[s]))
            v[s] = new
        if delta < 1e-10:
            break
    return v[start or mdp.start]


def reaches(mdp, policy, noisy=False):
    """Can the goal be reached from the start under the policy? noisy=True follows every possible move."""
    seen, todo = set(), [mdp.start]
    while todo:
        s = todo.pop()
        if s in seen:
            continue
        seen.add(s)
        if s in mdp.terminals:
            if not noisy:
                return True
            continue
        a = policy.get(s)
        if a is None:
            return False
        nxt = [s1 for p, s1 in mdp.T(s, a) if p > 0] if noisy else [mdp.go(s, a)]
        todo.extend(nxt)
    if not noisy:
        return False
    # every reachable cell must have a path to the goal with positive probability
    good, grew = set(mdp.terminals), True
    while grew:
        grew = False
        for s in mdp.states - good:
            a = policy.get(s)
            if a is not None and any(p > 0 and s1 in good for p, s1 in mdp.T(s, a)):
                good.add(s)
                grew = True
    return seen <= good


def route(mdp, policy, max_len=500):
    """The most likely path. When the chosen move hits a wall on purpose, it follows the likeliest slip instead."""
    path, s = [mdp.start], mdp.start
    while s not in mdp.terminals and len(path) <= max_len:
        a = policy.get(s)
        if a is None:
            break
        moves = [(p, s1) for p, s1 in mdp.T(s, a) if s1 != s and p > 0]
        if not moves:
            break
        s = max(moves, key=lambda m: m[0])[1]
        if s in path:
            break
        path.append(s)
    return path


# 3- Sampling, to check the exact numbers
def simulate(mdp, policy, rng, max_steps=1000):
    s, steps = mdp.start, 0
    while s not in mdp.terminals and steps < max_steps:
        s = mdp.step(s, policy[s], rng)
        steps += 1
    return steps
