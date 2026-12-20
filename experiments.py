"""Matched epsilon trials on multiple seeds. No updates during testing."""

import csv
from pathlib import Path
from statistics import mean

from training import POLICIES, Session, evaluate, metrics


def trial(cls, seed, epsilon, episodes=500, tests=100):
    agent = cls(seed)
    history = Session(agent, learn=True, epsilon=epsilon).run(episodes)
    yield "training", metrics(history)
    for phase, eps in (("exploring", epsilon), ("greedy", 0)):
        run = evaluate(agent, tests, seed=10000+seed, epsilon=eps)
        yield phase, metrics(run.history)


def main():
    path = Path("results/experiments.csv")
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["agent", "epsilon", "seed", "phase", "reward", "falls", "steps", "goal_rate"])
        print("With exploration:   reward    falls   moves   goals")
        for eps in (0, 0.05, 0.1, 0.2, 0.3):
            for name, cls in POLICIES.items():
                results = []
                for seed in range(40, 50):
                    for phase, values in trial(cls, seed, eps):
                        writer.writerow([name, eps, seed, phase, *values])
                        if phase == "exploring":
                            results.append(values)
                score, falls, moves, goals = map(mean, zip(*results))
                print(f"{name:11} {eps:.2f}  {score:8.2f}  {falls:7.3f}  {moves:6.2f}  {goals:6.1%}")


if __name__ == "__main__":
    main()
