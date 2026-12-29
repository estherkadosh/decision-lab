import random
import statistics

import pytest

from decision_lab import planning, world
from decision_lab.world import Noise


@pytest.fixture
def m():
    return world.load("configs/world.json")


def solve(m, epsilon=0.001):
    U, deltas = planning.value_iteration(m, epsilon=epsilon)
    return planning.best_policy(m, U), deltas


# 1- The original world
def test_planner_takes_a_shortest_route_and_avoids_the_pit(m):
    policy, deltas = solve(m)
    assert len(planning.route(m, policy)) - 1 == 18
    assert planning.pit_probability(m, policy) == 0
    assert deltas[-1] <= 0.001 * (1 - m.gamma) / m.gamma


def test_expected_steps_is_route_over_success(m):
    policy, _ = solve(m)
    assert planning.expected_steps(m, policy) == pytest.approx(18 / 0.8)
    det = m.with_(noise=Noise(success=1, stay=0))
    assert planning.expected_steps(det, policy) == pytest.approx(18)


def test_sampling_agrees_with_the_exact_answer(m):
    policy, _ = solve(m)
    rng = random.Random(3)
    runs = [planning.simulate(m, policy, rng) for _ in range(4000)]
    assert statistics.mean(runs) == pytest.approx(22.5, abs=0.25)
    assert min(runs) == 18


def test_a_policy_that_never_arrives_has_infinite_steps(m):
    stuck = {s: world.LEFT for s in m.states} | {m.goal: None}
    assert planning.expected_steps(m, stuck) == float("inf")
    assert not planning.reaches(m, stuck)


# 2- Uncertainty
def test_knowing_the_slip_rate_lowers_the_pit_risk():
    base = world.load("configs/cliff.json")
    naive, _ = solve(base)
    slippery = base.with_(noise=Noise.slippery(0.3))
    aware, _ = solve(slippery)
    assert planning.pit_probability(slippery, aware) < 0.1 < 0.6 < planning.pit_probability(slippery, naive)
    assert planning.expected_steps(slippery, aware) > planning.expected_steps(slippery, naive)


def test_original_tolerance_stops_too_early_at_low_discount(m):
    low = m.with_(gamma=0.1)
    loose, _ = solve(low)
    tight, _ = solve(low, epsilon=1e-9)
    assert planning.expected_steps(low, loose) == float("inf")
    assert planning.expected_steps(low, tight) == pytest.approx(22.5)


def test_expected_return_on_a_sure_route():
    from pathlib import Path
    m = world.load(Path(__file__).resolve().parent.parent / "configs/cliff.json")
    U, _ = planning.value_iteration(m)
    policy = planning.best_policy(m, U)
    steps = planning.expected_steps(m, policy)
    assert planning.expected_return(m, policy) == pytest.approx(m.goal_reward + m.step_reward * steps)
