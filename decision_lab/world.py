"""Grid world as a Markov decision process.

Grown from my Colab code. The grid conventions follow aima-python (MIT): x is the column, y the row,
actions are unit vectors, and a slip turns the action by 90 degrees.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

# 1- Actions
RIGHT, UP, LEFT, DOWN = (1, 0), (0, 1), (-1, 0), (0, -1)
ACTIONS = [RIGHT, UP, LEFT, DOWN]
NAMES = {RIGHT: "right", UP: "up", LEFT: "left", DOWN: "down", None: "none"}


def vector_add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def turn(action, direction):
    """direction -1 turns clockwise (a slip to the right), +1 counter-clockwise."""
    return ACTIONS[(ACTIONS.index(action) + direction) % 4]


# 2- Noise model
@dataclass(frozen=True)
class Noise:
    success: float = 0.8
    slip_right: float = 0.0
    slip_left: float = 0.0
    stay: float = 0.2

    def __post_init__(self):
        total = self.success + self.slip_right + self.slip_left + self.stay
        if abs(total - 1) > 1e-9 or min(self.success, self.slip_right, self.slip_left, self.stay) < 0:
            raise ValueError(f"probabilities must be non-negative and sum to 1, got {total}")

    @classmethod
    def slippery(cls, slip):
        """Moves as intended with 1 - slip, otherwise slides to either side."""
        return cls(success=1 - slip, slip_right=slip / 2, slip_left=slip / 2, stay=0.0)


# 3- The world
@dataclass
class GridMDP:
    rows: int
    cols: int
    start: tuple
    goal: tuple
    walls: frozenset
    pits: dict  # cell -> penalty
    step_reward: float = -1.0
    goal_reward: float = 100.0
    gamma: float = 0.9
    noise: Noise = field(default_factory=Noise)

    def __post_init__(self):
        self.walls = frozenset(self.walls)
        self.states = {(x, y) for x in range(self.cols) for y in range(self.rows) if (x, y) not in self.walls}
        for cell in (self.start, self.goal, *self.pits):
            if cell not in self.states:
                raise ValueError(f"{cell} is outside the grid or inside a wall")
        self.terminals = {self.goal}
        self._T = {s: {a: self._transitions(s, a) for a in ACTIONS} for s in self.states}

    # reward on arrival, as in my Colab code: every cell costs a step, the goal and pits add to it
    def R(self, s):
        if s == self.goal:
            return self.goal_reward + self.step_reward
        return self.step_reward + self.pits.get(s, 0.0)

    def actions(self, s):
        return [None] if s in self.terminals else ACTIONS

    def go(self, s, direction):
        nxt = vector_add(s, direction)
        return nxt if nxt in self.states else s

    def T(self, s, a):
        return [(0.0, s)] if a is None else self._T[s][a]

    def _transitions(self, s, a):
        n, out = self.noise, {}
        for p, nxt in ((n.success, self.go(s, a)), (n.slip_right, self.go(s, turn(a, -1))),
                       (n.slip_left, self.go(s, turn(a, 1))), (n.stay, s)):
            if p > 0:
                out[nxt] = out.get(nxt, 0.0) + p
        return [(p, nxt) for nxt, p in out.items()]

    def step(self, s, a, rng):
        """One sampled move."""
        r, acc = rng.random(), 0.0
        for p, nxt in self.T(s, a):
            acc += p
            if r < acc:
                return nxt
        return self.T(s, a)[-1][1]

    def with_(self, **change):
        """A copy with other settings."""
        values = {k: getattr(self, k) for k in ("rows", "cols", "start", "goal", "walls", "pits", "step_reward", "goal_reward", "gamma", "noise")}
        return GridMDP(**(values | change))


# 4- Configs use 1-based positions, like the originals
def from_config(cfg):
    to0 = lambda p: (p[0] - 1, p[1] - 1)  # noqa: E731
    tp = cfg.get("transition_probabilities", {})
    noise = Noise(success=tp.get("success", 0.8), slip_right=tp.get("slip_right", 0.0),
                  slip_left=tp.get("slip_left", 0.0), stay=tp.get("stay", 0.2))
    return GridMDP(rows=cfg["grid_size"]["rows"], cols=cfg["grid_size"]["cols"], start=to0(cfg["init_position"]),
                   goal=to0(cfg["goal_position"]), walls=frozenset(to0(w) for w in cfg["walls"]),
                   pits={to0(p["position"]): float(p["penalty"]) for p in cfg.get("pits", [])},
                   step_reward=float(cfg["step_reward"]), goal_reward=float(cfg["goal_reward"]),
                   gamma=float(cfg["gamma"]), noise=noise)


def load(path):
    return from_config(json.loads(Path(path).read_text(encoding="utf-8")))
