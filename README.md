# Cliff Walking · Q-learning vs SARSA

**Would you take a shortcut along a cliff if you sometimes make a random move?**

Two robots start on the bottom left of the same 4 × 12 board. Each wants to reach the goal on the bottom right. One learns a 13-step shortcut. The other takes 17 steps. Switch exploration back on and the longer route earns a better average score in our experiment.

![Comparison of Q-learning and SARSA with the greedy paths outlined above the training reward and cliff fall charts](docs/report.svg)

[Try the simulator](#try-the-simulator) · [The two updates](#one-step-two-predictions) · [Results](#what-changes-when-the-robots-explore) · [Reproduce](#reproduce-the-comparison)

## Try the simulator

Use Python 3.10 or newer. All code uses the standard library. The desktop view needs Tkinter and a graphical display. On Debian or Ubuntu, install `python3-tk` if Tkinter is missing.

```bash
git clone https://github.com/sankalpalokuliyanage/Cliff_Walking.git
cd Cliff_Walking
python simulator.py
```

1. Click **Train 500 from scratch**. Both agents start with empty tables and seed 42. Leave epsilon at 0.1.
2. Click **Run** in **Greedy test**. Follow the outlined cells. The first robot to finish waits for the other.
3. Select **Exploring test**. Click **Run** for each new pair of walks. The tables stay fixed, but the robots can try random moves. Look for a fall followed by a return to the start.
4. Click **Reset** and **One move** to watch the estimates change during training. **Run** continues across training episodes. Adjust the delay to slow down playback.

**Next walk** abandons the current pair and keeps the tables. Changing epsilon clears both tables. Each arrow points to a highest-valued action. A dot means a tie. The number is the rounded maximum Q-value. The four values for the current state appear under each board.

## Walk the board yourself

```text
 . . . . . . . . . . . .
 . . . . . . . . . . . .
 . . . . . . . . . . . .
 R # # # # # # # # # # G
```

Run `python environment.py`. Enter W, A, S or D to move. R resets the episode and Q quits. The map is deterministic. The same move from the same square always gives the same result.

| Event | Reward | What happens next |
| --- | ---: | --- |
| Safe move or blocked edge | −1 | Continue |
| Fall onto cells 37–46 | −100 | Return to state 36 in the same episode |
| Reach goal 47 | −1 | Finish |

Try W once, D eleven times and S once. That earns −13. Now start with a single D from the starting square before following that route. The fall adds a penalty of 100, so the score is −113. A fall replaces the ordinary step cost. This gives a useful check on the logs, **return = −steps − 99 × falls**.

The number of goals alone hides the cost of repeated falls. We also track episode return, moves, cliff falls and timeouts. Training and evaluation use a default limit of 500 moves. At this cutoff the final transition still has a next-state estimate. Only entering the goal removes that estimate.

## One step, two predictions

Both agents use a table with 48 rows and four columns in the order Up, Down, Left, Right. The cliff and goal rows never require decisions. In training, a robot draws a uniform random move with probability ε. Otherwise it chooses a highest-valued move, breaking ties randomly.

Imagine moving right from state 24 to state 25, one row above the cliff. The step costs one point. Suppose the notebook at 25 looks like this.

| Up | Down | Left | Right |
| ---: | ---: | ---: | ---: |
| −4 | −100 | −9 | −2 |

The robot happens to choose Down while exploring. With a discount factor of 1, what should it predict for the move that brought it here?

- **Q-learning, off-policy**, uses the best available next estimate. Its target is −1 + (−2) = **−3**.
- **SARSA, on-policy**, uses the action actually selected. Its target is −1 + (−100) = **−101**.

Both correct the current estimate by a fraction of the prediction error.

```python
new_q = old_q + alpha * (target - old_q)
```

With an initial estimate of zero and alpha 0.5, the two new estimates are −1.5 and −50.5. SARSA stands for State, Action, Reward, next State, next Action. [The training loop](training.py) carries that next action into the following move. Drawing a fresh action would break the connection between the update and the behavior.

The cliff penalty also includes the expected cost of starting over in the learning target. The immediate reward is still −100. At the goal the target is simply −1.

## What changes when the robots explore?

We used ten seeds (40–49), 500 training episodes per agent per seed, alpha 0.5 and gamma 1. Each trained table was then tested for 100 walks per seed in each evaluation mode. There are no updates during either test. The two algorithms share settings and seed numbers, but their paths can differ.

**Results with ε = 0.10 during training** — means per episode across seeds.

| Phase | Agent | Return | Falls | Moves |
| --- | --- | ---: | ---: | ---: |
| Training | Q-learning | −55.84 | 0.355 | 20.71 |
| Training | SARSA | −37.01 | 0.103 | 26.83 |
| Test with exploration | Q-learning | −47.47 | 0.305 | 17.28 |
| Test with exploration | SARSA | −22.95 | 0.034 | 19.58 |
| Greedy test | Q-learning | −13.00 | 0 | 13 |
| Greedy test | SARSA | −17.00 | 0 | 17 |

All 1,000 exploring test walks per agent reached the goal. Q-learning fell 305 times and SARSA fell 34 times. With exploration off, the shortcut saved four moves. Repeated greedy walks can be identical on a deterministic board.

### Epsilon sweep

Each row uses the same epsilon for training and the frozen exploring test. Falls are counts per walk, so the mean can exceed one.

| Epsilon | Q-learning return | SARSA return | Q-learning falls | SARSA falls |
| ---: | ---: | ---: | ---: | ---: |
| 0 | −13.00 | −13.00 | 0 | 0 |
| 0.05 | −29.12 | −28.84 | 0.140 | 0.024 |
| 0.10 | −47.47 | −22.95 | 0.305 | 0.034 |
| 0.20 | −108.78 | −50.87 | 0.864 | 0.152 |
| 0.30 | −200.63 | −52.20 | 1.699 | 0.198 |

At ε = 0.05, SARSA's extra walking cost nearly offsets the benefit of fewer falls. At ε = 0.10, avoiding falls makes a large difference. These are observations on this board with fixed hyperparameters. [Inspect all per-seed measurements](docs/experiments.csv).

## Reproduce the comparison

```bash
python main.py
python main.py --epsilon 0.2 --episodes 500 --tests 100 --seed 42 --out results/eps20
python experiments.py
python -m unittest discover -s tests -v
```

The first command runs one seed, including a random baseline. It produces the same example as the image at the top. The experiment command runs all ten seeds and five epsilon values. A single run and a ten-seed average need not match.

| Output | Contents |
| --- | --- |
| `results/episodes.csv` | Agent, phase, episode, reward, steps, falls and outcome |
| `results/q_table.csv` | All four action values per state for both learned agents |
| `results/report.svg` | Open in a browser to compare the learned policies and training curves |
| `results/experiments.csv` | Per-seed means for training and both test modes |

Use `python main.py --help` for all options. The simulator trains in memory. Use a different `--out` directory for each terminal comparison you want to keep.

The tests cover transitions, all cliff cells, both targets, action reuse, terminal and timeout handling, reproducibility, frozen evaluation, report structure and synchronized GUI controls. The GUI test uses a hidden Tk window and skips without a display.
