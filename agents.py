"""Action selection for the cliff walk."""

from random import Random

from environment import CliffWalkingEnvironment as Grid


class RandomAgent:
    """Pick any direction, including moves that hit an edge or the cliff."""

    def __init__(self, seed=None):
        self.rng = Random(seed)

    def select_action(self, state):
        return self.rng.randrange(Grid.num_actions)


# Both learning rules share the same table and exploration policy.
class TabularAgent(RandomAgent):
    def __init__(self, seed=None, alpha=0.5, gamma=1.0):
        super().__init__(seed)
        if not 0 < alpha <= 1 or not 0 <= gamma <= 1:
            raise ValueError("Require 0 < alpha <= 1 and 0 <= gamma <= 1.")
        self.alpha, self.gamma = alpha, gamma
        self.q = [[0.0] * Grid.num_actions for _ in range(Grid.num_states)]

    def best_actions(self, state):
        row = self.q[state]
        best = max(row)
        return [i for i, value in enumerate(row) if value == best]

    def select_action(self, state, epsilon=0.1):
        if not 0 <= epsilon <= 1:
            raise ValueError("Use epsilon in [0, 1].")
        if self.rng.random() < epsilon:
            return super().select_action(state)
        return self.rng.choice(self.best_actions(state))

    def bootstrap(self, next_state, next_action):
        raise NotImplementedError

    def update(self, state, action, reward, next_state, done, next_action=None):
        target = reward
        if not done:
            target += self.gamma * self.bootstrap(next_state, next_action)
        old = self.q[state][action]
        self.q[state][action] += self.alpha * (target - old)


class QLearningAgent(TabularAgent):
    """Off-policy: evaluate the best available next action."""

    def bootstrap(self, next_state, next_action):
        return max(self.q[next_state])


class SARSAAgent(TabularAgent):
    """On-policy: evaluate the action actually chosen for the next step."""

    def bootstrap(self, next_state, next_action):
        if next_action not in range(Grid.num_actions):
            raise ValueError("SARSA requires the next action on a nonterminal step.")
        return self.q[next_state][next_action]
