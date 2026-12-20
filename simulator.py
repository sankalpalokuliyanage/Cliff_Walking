"""Watch Q-learning and SARSA on the same board, one paired episode at a time."""

import tkinter as tk
from copy import deepcopy
from tkinter import ttk

from training import POLICIES, Session
from visualization import COLORS, MUTED, NAVY, WHITE, tile

MODES = ("Train", "Greedy test", "Exploring test")
DIRECTIONS = ("Up", "Down", "Left", "Right")


class Lab:
    def __init__(self, root):
        self.root = root
        root.title("Cliff Walking   /   Q-learning and SARSA")
        root.configure(bg=NAVY)
        self.timer = None
        self.mode = tk.StringVar(root, MODES[0])
        self.epsilon = tk.DoubleVar(root, 0.1)
        self.delay = tk.IntVar(root, 120)
        self.board = tk.Canvas(root, width=1090, height=488, bg=NAVY, highlightthickness=0)
        self.board.pack()
        controls = tk.Frame(root, bg=NAVY)
        controls.pack(pady=6)
        modes = ttk.Combobox(controls, textvariable=self.mode, state="readonly",
                             values=MODES, width=15)
        modes.pack(side="left", padx=5)
        modes.bind("<<ComboboxSelected>>", lambda _: self.switch())
        self.play = ttk.Button(controls, text="Run", command=self.toggle)
        self.play.pack(side="left", padx=4)
        for title, callback in [("One move", self.single), ("Next walk", self.restart),
                                ("Train 500 from scratch", self.batch), ("Reset", self.reset)]:
            ttk.Button(controls, text=title, command=callback).pack(side="left", padx=4)
        options = tk.Frame(root, bg=NAVY)
        options.pack(pady=12)
        ttk.Label(options, text="Epsilon (change resets training)").pack(side="left", padx=6)
        eps = ttk.Combobox(options, textvariable=self.epsilon, state="readonly",
                           values=(0.0, 0.05, 0.1, 0.2, 0.3), width=6)
        eps.pack(side="left")
        eps.bind("<<ComboboxSelected>>", lambda _: self.reset())
        tk.Scale(options, from_=10, to=600, resolution=10, variable=self.delay,
                 label="Delay (ms)", length=220, orient="horizontal", bg=NAVY,
                 fg=WHITE, highlightthickness=0).pack(side="left", padx=24)
        self.reset()

    def pause(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
        self.timer = None
        self.play.config(text="Run")

    def reset(self):
        self.pause()
        self.mode.set("Train")
        self.training = [Session(cls(42), learn=True, epsilon=self.epsilon.get())
                         for cls in POLICIES.values()]
        self.sessions = self.training
        self.draw()

    def batch(self):
        self.reset()
        for session in self.training:
            session.run(500)
        self.mode.set("Greedy test")
        self.switch()

    def switch(self):
        self.pause()
        if self.mode.get() == "Train":
            self.sessions = self.training
        else:
            eps = self.epsilon.get() if self.mode.get() == "Exploring test" else 0
            self.sessions = []
            for source in self.training:
                agent = deepcopy(source.agent)
                agent.rng.seed(10042)
                self.sessions.append(Session(agent, epsilon=eps))
        self.draw()

    def restart(self):
        self.pause()
        for session in self.sessions:
            session.begin()
        self.draw()

    def advance(self):
        # The faster robot waits at the goal so episode numbers stay aligned.
        if all(s.outcome for s in self.sessions):
            for s in self.sessions:
                s.begin()
        for session in self.sessions:
            if not session.outcome:
                session.advance()
        self.draw()

    def single(self):
        self.pause()
        self.advance()

    def toggle(self):
        if self.timer is not None:
            self.pause()
        else:
            self.play.config(text="Pause")
            self.tick()

    def tick(self):
        self.timer = None
        self.advance()
        if self.mode.get() != "Train" and all(s.outcome for s in self.sessions):
            self.pause()
        else:
            self.timer = self.root.after(self.delay.get(), self.tick)

    def draw(self):
        board = self.board
        board.delete("all")

        def text(x, y, value, size=11, fg=WHITE, anchor="w"):
            board.create_text(x, y, text=value, fill=fg, anchor=anchor,
                              font=("Segoe UI", size, "bold"))

        text(22, 25, "CLIFF WALKING", 16)
        text(1060, 25, f"{self.mode.get()}    /    ε = {self.sessions[0].epsilon:.2f}", 13, MUTED, "e")
        for index, (name, s) in enumerate(zip(POLICIES, self.sessions)):
            left = 22 + 536*index
            accent = COLORS[index]
            text(left, 75, name, 17, accent)
            text(left+498, 75, f"Trained: {len(self.training[index].history)} episodes", 11, MUTED, "e")
            for state in range(s.env.num_states):
                row, col = divmod(state, s.env.COLS)
                x, y = left+19+col*42, 133+row*58
                bg, arrow, value = tile(s.agent, state)
                edge = accent if state in s.path else bg
                board.create_rectangle(x-18, y-26, x+18, y+26, fill=bg, outline=edge, width=2)
                if state == s.env.state:
                    board.create_oval(x-13, y-21, x+13, y+5, fill=accent, outline="")
                    text(x, y-8, "R", 11, NAVY, "center")
                else:
                    text(x, y-8, arrow, 15, WHITE, "center")
                text(x, y+14, value or ("Goal" if state == s.env.GOAL else ""), 9, WHITE, "center")
            text(left, 360, f"Steps {len(s.path)-1}     Falls {s.env.falls}     Return {s.score}", 13)
            status = s.outcome or f"Next: {DIRECTIONS[s.action]}"
            if s.last_reward == -100:
                status += "    /    Fall: back at start"
            text(left, 394, f"State {s.env.state}    /    {status}", 11, accent)
            values = "    ".join(f"{n} {q:.1f}" for n, q in zip(DIRECTIONS, s.agent.q[s.env.state]))
            text(left, 425, values, 10, MUTED)
        text(545, 469, "R = robot     × = cliff     Outline = visited     Arrow = greedy move     Number = highest Q",
             11, MUTED, "center")


if __name__ == "__main__":
    root = tk.Tk()
    Lab(root)
    root.mainloop()
