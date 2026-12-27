"""Learning without a model: my Q-learning agent from Colab, with a seeded random source.

Exploration (GLIE): with probability 1/episode the agent rates an action at the optimistic value R+ instead of its Q-value.
Learning rate alpha(n) = 60 / (59 + n), where n counts visits to the state-action pair. Update rule as in AIMA figure 23.8.

terminal_value=False is the original: on arrival the agent forgets the previous state before the goal's reward is stored,
so the reward never enters the Q-table. It still learns here only because every step costs 1. True stores it first.
"""
from collections import defaultdict

from decision_lab.world import ACTIONS


# 1- The agent
class QLearningAgent:
    def __init__(self, mdp, rng, Ne=5, Rplus=10.0, alpha=lambda n: 60.0 / (59 + n), terminal_value=True):
        self.mdp, self.rng, self.gamma, self.terminal_value = mdp, rng, mdp.gamma, terminal_value
        self.Ne, self.Rplus, self.alpha = Ne, Rplus, alpha
        self.Q, self.Nsa = defaultdict(float), defaultdict(float)
        self.s = self.a = self.r = None
        self.episode = 0

    def f(self, u, n):
        epsilon = 1.0 / max(1, self.episode)
        return self.Rplus if self.rng.random() < epsilon else u

    def actions(self, s):
        return [None] if s in self.mdp.terminals else ACTIONS

    def __call__(self, percept):
        s1, r1 = percept
        Q, Nsa, s, a, r = self.Q, self.Nsa, self.s, self.a, self.r
        if s in self.mdp.terminals or (self.terminal_value and s1 in self.mdp.terminals):
            Q[s1 if s1 in self.mdp.terminals else s, None] = r1
        if s is not None:
            Nsa[s, a] += 1
            best_next = max(Q[s1, a1] for a1 in self.actions(s1))
            Q[s, a] += self.alpha(Nsa[s, a]) * (r + self.gamma * best_next - Q[s, a])
        if s1 in self.mdp.terminals:
            self.s = self.a = self.r = None
        else:
            self.s, self.r = s1, r1
            self.a = max(self.actions(s1), key=lambda a1: self.f(Q[s1, a1], Nsa[s1, a1]))
        return self.a

    def policy(self):
        """Greedy policy. An untried state keeps the first action, as in the original get_policy."""
        out = {}
        for s in self.mdp.states:
            if s in self.mdp.terminals:
                out[s] = None
                continue
            best, best_q = None, float("-inf")
            for a in ACTIONS:
                q = self.Q.get((s, a), 0.0)
                if q > best_q:
                    best, best_q = a, q
            out[s] = best
        return out


# 2- One episode. The percept carries the reward of the current cell
def run_trial(agent, mdp, max_steps=1000):
    agent.s = agent.a = agent.r = None  # a cut episode must not leak into the next one
    s, steps, total = mdp.start, 0, 0.0
    while True:
        a = agent((s, mdp.R(s)))
        if a is None or steps >= max_steps:
            return steps, total
        s = mdp.step(s, a, agent.rng)
        total += mdp.R(s)
        steps += 1


def greedy_reaches_goal(mdp, policy, max_steps=100):
    """The original test_policy: follow the greedy policy with every move succeeding, no revisits."""
    s, seen = mdp.start, set()
    for _ in range(max_steps):
        if s in mdp.terminals:
            return True
        if s in seen or policy.get(s) is None:
            return False
        seen.add(s)
        s = mdp.go(s, policy[s])
    return False


# 3- Train until the greedy policy reaches the goal, checked as in the original schedule
def train(mdp, rng, max_episodes=1000, max_steps=1000, check_every=50, always_after=100, terminal_value=True):
    agent = QLearningAgent(mdp, rng, terminal_value=terminal_value)
    steps_curve, reward_curve, solved_at = [], [], None
    for ep in range(1, max_episodes + 1):
        agent.episode = ep
        steps, total = run_trial(agent, mdp, max_steps)
        steps_curve.append(steps)
        reward_curve.append(total)
        if (ep % check_every == 0 or ep >= always_after) and greedy_reaches_goal(mdp, agent.policy()):
            solved_at = ep
            break
    return {"agent": agent, "policy": agent.policy(), "episodes": len(steps_curve), "solved_at": solved_at,
            "experience": sum(steps_curve), "steps_curve": steps_curve, "reward_curve": reward_curve}
