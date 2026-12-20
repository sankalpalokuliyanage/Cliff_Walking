"""Shared episode loop. The next action sampled for SARSA is carried forward."""

from copy import deepcopy
from dataclasses import dataclass
from statistics import mean

from agents import QLearningAgent, SARSAAgent, TabularAgent
from environment import CliffWalkingEnvironment as Grid

POLICIES = {"Q-learning": QLearningAgent, "SARSA": SARSAAgent}


@dataclass(frozen=True)
class Episode:
    episode: int
    reward: int
    steps: int
    falls: int
    outcome: str


class Session:
    def __init__(self, agent, *, learn=False, epsilon=0, limit=500):
        if limit < 1 or not 0 <= epsilon <= 1:
            raise ValueError("Use a positive step limit and epsilon in [0, 1].")
        if learn and not isinstance(agent, TabularAgent):
            raise TypeError("Choose a learning agent for training.")
        self.agent = agent
        self.learn = learn
        self.epsilon = epsilon
        self.limit = limit
        self.env = Grid()
        self.history = []
        self.begin()

    def choose(self, state):
        if isinstance(self.agent, TabularAgent):
            return self.agent.select_action(state, self.epsilon)
        return self.agent.select_action(state)

    def begin(self):
        self.path = [self.env.reset()]
        self.score = 0
        self.last_reward = None
        self.outcome = ""
        self.action = self.choose(self.env.state)

    def advance(self):
        if self.outcome:
            self.begin()
        state, action = self.env.state, self.action
        nxt, reward, done = self.env.step(action)
        # A fall continues from START. Only the goal has no successor action.
        self.action = None if done else self.choose(nxt)
        if self.learn:
            self.agent.update(state, action, reward, nxt, done, self.action)
        self.path.append(nxt)
        self.last_reward = reward
        self.score += reward
        steps = len(self.path) - 1
        if done or steps >= self.limit:
            self.outcome = "goal" if done else "timeout"
            self.history.append(Episode(len(self.history)+1, self.score, steps,
                                        self.env.falls, self.outcome))
        return state, action, reward, nxt

    def run(self, episodes):
        if episodes < 1:
            raise ValueError("Use a positive episode count.")
        end = len(self.history) + episodes
        while len(self.history) < end:
            self.advance()
        return self.history


def evaluate(agent, episodes=100, *, seed=10042, epsilon=0, limit=500):
    frozen = deepcopy(agent)
    frozen.rng.seed(seed)
    session = Session(frozen, epsilon=epsilon, limit=limit)
    session.run(episodes)
    return session


def metrics(rows):
    return (mean(r.reward for r in rows), mean(r.falls for r in rows),
            mean(r.steps for r in rows), mean(r.outcome == "goal" for r in rows))
