"""Cliff Walking on a deterministic 4 x 12 grid, numbered row by row."""

from numbers import Integral


class CliffWalkingEnvironment:
    """A fall sends the robot back to the start. Only the goal ends a walk."""

    ROWS, COLS = 4, 12
    num_states = ROWS * COLS
    START = (ROWS - 1) * COLS
    GOAL = num_states - 1
    CLIFF = frozenset(range(START + 1, GOAL))

    UP, DOWN, LEFT, RIGHT = range(4)
    MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))
    num_actions = len(MOVES)

    def __init__(self):
        self.reset()

    def reset(self) -> int:
        """Start a new episode and clear the fall counter."""
        self.state = self.START
        self.falls = 0
        return self.state

    @property
    def done(self) -> bool:
        return self.state == self.GOAL

    def step(self, action: int) -> tuple[int, int, bool]:
        """Return (next_state, reward, done). Even a blocked move costs one point."""
        if self.done:
            raise RuntimeError("Goal reached. Call reset() before moving again.")
        if isinstance(action, bool) or not isinstance(action, Integral):
            raise TypeError("Action must be an integer.")
        if not 0 <= action < self.num_actions:
            raise ValueError("Choose UP (0), DOWN (1), LEFT (2) or RIGHT (3).")

        row, col = divmod(self.state, self.COLS)
        dr, dc = self.MOVES[action]
        row += dr
        col += dc
        if not (0 <= row < self.ROWS and 0 <= col < self.COLS):
            return self.state, -1, False

        destination = row * self.COLS + col
        if destination in self.CLIFF:
            # Keep the same episode and its accumulated fall count.
            self.falls += 1
            self.state = self.START
            return self.state, -100, False

        self.state = destination
        return self.state, -1, self.done

    def render(self) -> str:
        tiles = ["."] * self.num_states
        for cell in self.CLIFF:
            tiles[cell] = "#"
        tiles[self.START] = "S"
        tiles[self.GOAL] = "G"
        tiles[self.state] = "R"
        return "\n".join(
            " ".join(tiles[i:i + self.COLS])
            for i in range(0, self.num_states, self.COLS)
        )


def play():
    env = CliffWalkingEnvironment()
    keys = {"w": env.UP, "s": env.DOWN, "a": env.LEFT, "d": env.RIGHT}
    steps = score = 0
    print("R = robot, S = start, # = cliff, G = goal, . = safe ground")
    print(env.render())
    while True:
        try:
            key = input("W/A/S/D to move, R to reset, Q to quit: ").strip().lower()
        except EOFError:
            break
        if key == "q":
            break
        if key == "r":
            env.reset()
            steps = score = 0
        elif env.done:
            print("Press R to start another episode.")
            continue
        elif key in keys:
            state, reward, done = env.step(keys[key])
            steps += 1
            score += reward
            if reward == -100:
                print("Fell off the cliff! Back at the start. Keep going.")
            if done:
                print("Goal reached!")
            print(f"State {state} | Reward {reward} | Steps {steps} | Falls {env.falls} | Score {score}")
        else:
            print("Unknown key.")
            continue
        print(env.render())


if __name__ == "__main__":
    play()
