"""Action selection for the cliff walk."""

from random import Random

from environment import CliffWalkingEnvironment as Grid


class RandomAgent:
    """Pick any direction, including moves that hit an edge or the cliff."""

    def __init__(self, seed=None):
        self.rng = Random(seed)

    def select_action(self, state):
        return self.rng.randrange(Grid.num_actions)
