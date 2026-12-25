"""Play a fresh 2C.2 specialist each time the rules change."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import pygame as pg

from experiment2b.game import Game, LABELS, LINES
from experiment2b.play import BOARD, RESET, SWITCHES, SAMPLES, SYMBOL, Explorer, center
from experiment2c.generate import ARCH
from ui import COLORS, INK, MUTED, PAPER, TINT, mark
from .model import Generator

RUN = Path(__file__).resolve().parents[1] / "runs/2c2-full"
MODELS = {k: pg.Rect(808 + 61*i, 89, 54, 38) for i, k in enumerate(ARCH)}
VERSIONS = {k: pg.Rect(808 + 122*i, 140, 115, 36) for i, k in enumerate(("best", "final"))}
SIDES = {k: pg.Rect(808 + 122*i, 565, 115, 36) for i, k in enumerate((1, -1))}


class LiveMatch(Explorer):
    def __init__(self, root=RUN):
        self.root = root
        self.best = json.loads((root/"best/selection.json").read_text())
        self.final_epoch = json.loads((root/"settings.json").read_text())["epochs"]
        self.name = max(ARCH, key=lambda k: self.best[k]["score"])
        self.version = "best"
        self.human = 1
        self.generation = 0
        self.generators = {}
        self.player = None
        self.reply_at = None
        super().__init__()

    @property
    def epoch(self):
        return self.best[self.name]["epoch"] if self.version == "best" else self.final_epoch

    def select(self, config):
        # The existing explorer rejects invalid and test masks before inference.
        self.player = self.reply_at = None
        super().select(config)
        if self.game is None:
            return
        key = (self.name, self.version)
        if key not in self.generators:
            self.generators[key] = Generator.load(self.root/self.version/(self.name+".npz"))
        # Cache only the generator. Even revisiting a rule makes a new player.
        start = perf_counter_ns()
        self.player = self.generators[key].generate(self.config)
        self.micros = (perf_counter_ns()-start)/1000
        self.generation += 1
        self.schedule()

    def schedule(self):
        self.reply_at = None
        if self.game and self.game.result is None and self.game.turn != self.human:
            self.reply_at = pg.time.get_ticks() + 420

    def restart(self):
        if self.player:
            self.game = Game(self.config)
        self.schedule()

    def click(self, pos):
        for choices, attr in ((MODELS, "name"), (VERSIONS, "version"), (SIDES, "human")):
            for value, rect in choices.items():
                if rect.collidepoint(pos):
                    if value != getattr(self, attr):
                        setattr(self, attr, value)
                        if attr == "human":
                            self.restart()
                        else:
                            self.select(self.config)
                    return
        if RESET.collidepoint(pos):
            self.restart()
        elif BOARD.collidepoint(pos):
            if self.game and self.game.turn == self.human:
                super().click(pos)
                self.schedule()
        else:
            super().click(pos)

    def update(self, now):
        if self.reply_at is not None and now >= self.reply_at:
            self.reply_at = None
            # Only the generated player chooses moves. No rules, search or training.
            self.game.play(*self.player.choose_move(self.game.board, self.game.turn))

    def status(self):
        if not self.game or self.game.result == 0:
            return super().status()
        if self.game.result is not None:
            return "You win!" if self.game.result == self.human else "Specialist wins"
        who = "Your turn" if self.game.turn == self.human else "Specialist"
        return f"{who}  ({SYMBOL[self.game.turn]})"


def draw(screen, fonts, app):
    mouse = pg.mouse.get_pos()

    def text(s, x, y, size=15, color=INK, centered=False):
        image = fonts[size].render(s, True, color)
        rect = image.get_rect()
        if centered:
            rect.center = (x, y)
        else:
            rect.midleft = (x, y)
        screen.blit(image, rect)

    def box(rect, color, radius=10):
        pg.draw.rect(screen, color, rect, border_radius=radius)

    def button(rect, name, active=False):
        box(rect, INK if active else TINT[1] if rect.collidepoint(mouse) else "white")
        text(name, *rect.center, 15, "white" if active else INK, True)

    screen.fill(PAPER)
    text("2C.2    /    LIVE SPECIALIST", 32, 32, 13, COLORS[1])
    text(app.status(), 32, 72, 28)
    reverse = app.config[-1]
    text("Complete an active line to " + ("lose" if reverse else "win"), 32, 111, 15,
         COLORS[-1] if reverse else MUTED)
    box(BOARD, "white", 18)
    game = app.game
    if game:
        for i in range(9):
            x, y = center(i)
            tile = pg.Rect(x-64, y-64, 128, 128)
            if any(i in line for line in game.lines):
                box(tile, TINT[game.turn])
            elif game.result is None and game.turn == app.human and not game.board.flat[i] and tile.collidepoint(mouse):
                box(tile, PAPER)
        for offset in (132, 264):
            pg.draw.line(screen, "#DCE2EC", (32+offset,154), (32+offset,524), 2)
            pg.draw.line(screen, "#DCE2EC", (45,141+offset), (415,141+offset), 2)
        for i, line in enumerate(LINES):
            hover = SWITCHES[i].collidepoint(mouse)
            if hover or app.config[i]:
                pg.draw.line(screen, COLORS[1] if hover else "#DFE4FB",
                             center(line[0]), center(line[-1]), 6)
        for i, player in enumerate(game.board.flat):
            if player:
                mark(screen, player, center(i))
        for line in game.lines:
            pg.draw.line(screen, INK, center(line[0]), center(line[-1]), 5)
    else:
        text("Change a rule or sample another configuration", *BOARD.center, 15, MUTED, True)
    button(RESET, "Restart round", True)
    text("Game rules", 476, 37, 23)
    text((app.dataset or "invalid").upper(), 476, 79, 13, COLORS[1])
    text(" ".join(map(str, app.config)), 590, 79, 15, MUTED)
    for i, rect in enumerate(SWITCHES):
        on = app.config[i]
        box(rect, TINT[1] if rect.collidepoint(mouse) else "white")
        text(str(i), rect.x+14, rect.centery, 13, MUTED)
        text(LABELS[i], rect.x+42, rect.centery)
        color = COLORS[-1] if i == 8 else COLORS[1]
        box((rect.right-58, rect.y+8, 44, 24), color if on else "#BCC5D5", 12)
        pg.draw.circle(screen, "white", (rect.right-(26 if on else 46), rect.centery), 9)
    text("Sample a configuration", 476, 537, 13, MUTED)
    for name, rect in SAMPLES.items():
        button(rect, name.title())
    text("Hypernetwork", 808, 37, 23)
    text(f"Generator {app.name}   /   Epoch {app.epoch}", 808, 67, 13, MUTED)
    for key, rect in MODELS.items():
        button(rect, key, app.name == key)
    for key, rect in VERSIONS.items():
        button(rect, key.title(), app.version == key)
    box((797, 195, 260, 325), "white", 16)
    if app.player:
        text(f"Specialist #{app.generation}", 811, 222, 20)
        text(f"89 parameters   /   {app.micros:.0f} us", 811, 252, 13, MUTED)
        hint = "Hover a weight or bias"
        p = app.player
        # Each row is one hidden neuron: nine inputs, bias, output weight.
        for j in range(11):
            text(str(j+1) if j < 9 else ("b" if j == 9 else "out"), 821+j*20, 281, 12, MUTED, True)
        for i in range(8):
            for j, value in enumerate([*p.W1[i], p.b1[i], p.W2[0,i]]):
                rect = pg.Rect(812+j*20, 296+i*20, 18, 18)
                color = COLORS[1 if value >= 0 else -1]
                box(rect, pg.Color(PAPER).lerp(pg.Color(color), min(abs(float(value)), 1.)), 4)
                if rect.collidepoint(mouse):
                    name = f"Input {j+1}" if j < 9 else ("Bias" if j == 9 else "Output")
                    hint = f"Unit {i+1}   {name}   {value:+.5f}"
        text(f"Output bias   {p.b2[0]:+.5f}", 811, 472, 13)
        text(hint, 811, 498, 13, MUTED)
    else:
        text("No specialist generated", 811, 223, 15, MUTED)
    text("Your side", 808, 541, 13, MUTED)
    for side, rect in SIDES.items():
        button(rect, "Play " + SYMBOL[side], app.human == side)
    text("Pale board lines are active. Changing a rule generates a new opponent and restarts play.", 32, 630, 13, MUTED)
    text("Blue +     Orange -", 808, 630, 13, MUTED)
    pg.display.flip()


def run(root):
    app = LiveMatch(root)
    pg.display.init()
    pg.font.init()
    pg.display.set_caption("2C.2 | Live specialist")
    screen = pg.display.set_mode((1080, 654))
    fonts = {n: pg.font.SysFont("segoeui", n, bold=True) for n in (12, 13, 15, 20, 23, 28)}
    clock = pg.time.Clock()
    while True:
        for event in pg.event.get():
            if event.type == pg.QUIT:
                pg.quit()
                return
            if event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
                app.click(event.pos)
        app.update(pg.time.get_ticks())
        draw(screen, fonts, app)
        clock.tick(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    run(parser.parse_args().run)
