import random

import pytest

from decision_lab import learning, planning, world


@pytest.fixture
def m():
    return world.load("configs/world.json")


# 1- The agent
def test_same_seed_same_run(m):
    a = learning.train(m, random.Random(5), max_episodes=60)
    b = learning.train(m, random.Random(5), max_episodes=60)
    assert a["steps_curve"] == b["steps_curve"] and a["policy"] == b["policy"]


def test_learner_finds_the_planners_route(m):
    run = learning.train(m, random.Random(1))
    assert run["solved_at"] is not None
    assert planning.expected_steps(m, run["policy"]) == pytest.approx(22.5)
    assert planning.pit_probability(m, run["policy"]) == 0


def test_original_update_never_stores_the_goal_reward(m):
    old = learning.QLearningAgent(m, random.Random(2), terminal_value=False)
    new = learning.QLearningAgent(m, random.Random(2))
    for ep in range(1, 20):
        old.episode = new.episode = ep
        learning.run_trial(old, m)
        learning.run_trial(new, m)
    assert old.Q[m.goal, None] == 0
    assert new.Q[m.goal, None] == m.R(m.goal)


def test_a_cut_episode_does_not_leak(m):
    agent = learning.QLearningAgent(m, random.Random(4))
    agent.episode = 1
    steps, _ = learning.run_trial(agent, m, max_steps=5)
    assert steps == 5
    learning.run_trial(agent, m, max_steps=0)
    assert agent.s == m.start  # fresh start, no update from the old cell


def test_greedy_check_follows_the_original_rules(m):
    right = {s: world.RIGHT for s in m.states} | {m.goal: None}
    assert not learning.greedy_reaches_goal(m, right)
    up_then_right = {s: (world.UP if s[0] == 0 else world.RIGHT) for s in m.states} | {m.goal: None}
    up_then_right[(0, 9)] = world.RIGHT
    assert learning.greedy_reaches_goal(m, up_then_right)
