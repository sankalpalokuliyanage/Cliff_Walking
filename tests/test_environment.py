import unittest

from environment import CliffWalkingEnvironment


class CliffWalkingTests(unittest.TestCase):
    def setUp(self):
        self.env = CliffWalkingEnvironment()

    def test_layout(self):
        e = self.env
        self.assertEqual(e.state, 36)
        self.assertEqual(e.CLIFF, set(range(37, 47)))
        self.assertEqual(e.render().splitlines(), [" ".join(["."] * 12)] * 3 +
                         ["R # # # # # # # # # # G"])

    def test_every_cliff_cell_returns_to_start_in_same_episode(self):
        e = self.env
        self.assertEqual(e.step(e.RIGHT), (36, -100, False))
        for column in range(1, 11):
            e.step(e.UP)
            for _ in range(column):
                e.step(e.RIGHT)
            self.assertEqual(e.step(e.DOWN), (36, -100, False))
        self.assertEqual(e.falls, 11)
        self.assertEqual(e.reset(), 36)
        self.assertEqual(e.falls, 0)

    def test_short_and_safer_routes(self):
        e = self.env
        for height, expected in [(1, -13), (2, -15)]:
            e.reset()
            moves = [e.UP] * height + [e.RIGHT] * 11 + [e.DOWN] * height
            results = [e.step(action) for action in moves]
            self.assertEqual(sum(r for _, r, _ in results), expected)
            self.assertEqual(results[-1], (47, -1, True))
            self.assertEqual(e.falls, 0)
            with self.assertRaises(RuntimeError):
                e.step(e.LEFT)

    def test_all_edges_block_without_wrapping(self):
        e = self.env
        for action in (e.LEFT, e.DOWN):
            self.assertEqual(e.step(action), (36, -1, False))
        for _ in range(3):
            e.step(e.UP)
        self.assertEqual(e.step(e.UP), (0, -1, False))
        for _ in range(11):
            e.step(e.RIGHT)
        self.assertEqual(e.step(e.RIGHT), (11, -1, False))
        self.assertEqual(e.step(e.LEFT), (10, -1, False))

    def test_invalid_actions_leave_robot_in_place(self):
        for action in (True, 1.0, "Right"):
            with self.assertRaises(TypeError):
                self.env.step(action)
        for action in (-1, 4):
            with self.assertRaises(ValueError):
                self.env.step(action)
        self.assertEqual(self.env.state, 36)
