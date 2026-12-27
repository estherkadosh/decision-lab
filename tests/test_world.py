import pytest

from decision_lab import world
from decision_lab.world import DOWN, LEFT, RIGHT, UP, GridMDP, Noise


@pytest.fixture
def m():
    return world.load("configs/world.json")


# 1- Config and rewards
def test_config_positions_are_one_based(m):
    assert m.start == (0, 0) and m.goal == (9, 9)
    assert (3, 3) in m.walls and (3, 3) not in m.states
    assert m.pits == {(9, 7): -100.0}
    assert len(m.states) == 100 - 6


def test_rewards_match_the_original_grid(m):
    assert m.R((0, 0)) == -1
    assert m.R(m.goal) == 99  # goal reward plus the step
    assert m.R((9, 7)) == -101


# 2- Moves
def test_walls_and_edges_keep_the_agent_in_place(m):
    assert m.go((0, 0), LEFT) == (0, 0)
    assert m.go((2, 3), RIGHT) == (2, 3)  # wall at (3, 3)
    assert m.go((2, 2), UP) == (2, 3)


def test_transitions_sum_to_one(m):
    for s in m.states:
        for a in m.actions(s):
            if a is not None:
                assert sum(p for p, _ in m.T(s, a)) == pytest.approx(1)


def test_slips_turn_ninety_degrees():
    assert world.turn(UP, -1) == RIGHT and world.turn(UP, 1) == LEFT and world.turn(DOWN, -1) == LEFT
    m = GridMDP(3, 3, (1, 1), (2, 2), frozenset(), {}, noise=Noise.slippery(0.2))
    assert dict((s1, p) for p, s1 in m.T((1, 1), UP)) == pytest.approx({(1, 2): 0.8, (2, 1): 0.1, (0, 1): 0.1})


def test_bad_noise_and_bad_cells_are_rejected():
    with pytest.raises(ValueError):
        Noise(success=0.9, stay=0.2)
    with pytest.raises(ValueError):
        GridMDP(3, 3, (1, 1), (5, 5), frozenset(), {})
