"""Compare the two training policies and evaluate them without learning."""

import argparse
import csv
from dataclasses import astuple
from pathlib import Path

from agents import RandomAgent
from visualization import report
from training import POLICIES, Session, evaluate, metrics


def compare(args):
    print("Agent         Phase          Reward    Falls    Steps     Goals")
    sessions = {}
    records = []
    for name in [*POLICIES, "Random"]:
        if name == "Random":
            phases = {"baseline": evaluate(RandomAgent(), args.tests,
                                           seed=args.seed+10000, limit=args.limit)}
        else:
            agent = POLICIES[name](args.seed, args.alpha, args.gamma)
            training = Session(agent, learn=True, epsilon=args.epsilon, limit=args.limit)
            training.run(args.episodes)
            phases = {"training": training}
            for phase, eps in (("exploring", args.epsilon), ("greedy", 0)):
                phases[phase] = evaluate(agent, args.tests, epsilon=eps,
                                         seed=args.seed+10000, limit=args.limit)
            sessions[name] = phases
        for phase, session in phases.items():
            reward, falls, steps, goals = metrics(session.history)
            print(f"{name:13} {phase:12} {reward:9.2f} {falls:8.2f} {steps:8.2f} {goals:9.1%}")
            records.extend((name, phase, *astuple(row)) for row in session.history)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "episodes.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["agent", "phase", "episode", "reward", "steps", "falls", "outcome"])
        writer.writerows(records)
    with (args.out / "q_table.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["agent", "state", "up", "down", "left", "right"])
        for name, phases in sessions.items():
            for state, row in enumerate(phases["training"].agent.q):
                writer.writerow([name, state, *row])
    report(args.out / "report.svg", sessions)
    return sessions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--tests", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--gamma", type=float, default=1)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    try:
        compare(args)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
