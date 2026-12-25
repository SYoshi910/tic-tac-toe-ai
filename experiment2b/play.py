"""Local two-player rule explorer. No model or test gameplay."""
import random
import pygame as pg

from ui import mark, INK, PAPER, COLORS, TINT, MUTED
from .game import Game, LABELS, LINES
from .split import load

BOARD = pg.Rect(32, 141, 396, 396)
RESET = pg.Rect(32, 557, 396, 44)
SWITCHES = [pg.Rect(476, 111 + i * 46, 288, 40) for i in range(9)]
SAMPLES = {"training": pg.Rect(476, 557, 139, 44),
           "validation": pg.Rect(625, 557, 139, 44)}
SYMBOL = {1: "X", -1: "O"}


def center(cell):
    row, col = divmod(cell, 3)
    return BOARD.x + 66 + col * 132, BOARD.y + 66 + row * 132


class Explorer:
    def __init__(self):
        self.members = load()
        self.select(max(c for c, name in self.members.items() if name == "training" and not c[8]))

    def select(self, config):
        self.config = tuple(config)
        self.dataset = self.members.get(self.config)
        self.game = Game(self.config) if self.dataset in SAMPLES else None

    def click(self, pos):
        for i, rect in enumerate(SWITCHES):
            if rect.collidepoint(pos):
                bits = list(self.config)
                bits[i] ^= 1
                self.select(bits)
                return
        for name, rect in SAMPLES.items():
            if rect.collidepoint(pos):
                self.select(random.choice([c for c, split in self.members.items() if split == name]))
                return
        if RESET.collidepoint(pos):
            self.select(self.config)
        elif self.game and BOARD.collidepoint(pos):
            self.game.play((pos[1] - BOARD.y) // 132, (pos[0] - BOARD.x) // 132)

    def status(self):
        if not self.dataset:
            return "Enable at least one line"
        if not self.game:
            return "Test set locked"
        if self.game.result is None:
            return f"{SYMBOL[self.game.turn]}'s turn"
        if self.game.result == 0:
            return "Draw"
        return f"{SYMBOL[self.game.result]} wins"


def draw(screen, fonts, app):
    def label(value, x, y, size=16, color=INK, middle=False):
        image = fonts[size].render(value, True, color)
        rect = image.get_rect()
        if middle:
            rect.center = x, y
        else:
            rect.midleft = x, y
        screen.blit(image, rect)

    def box(rect, color, radius=12):
        pg.draw.rect(screen, color, rect, border_radius=radius)

    mouse = pg.mouse.get_pos()
    screen.fill(PAPER)
    label("EXPERIMENT  2B    /    LOCAL PLAY", 32, 29, 13, MUTED)
    label(app.status(), 32, 70, 28)
    reverse = app.config[8]
    label("Complete an active line to " + ("lose" if reverse else "win"),
          32, 111, 16, COLORS[-1] if reverse else MUTED)
    label("Game rules", 476, 37, 24)
    label((app.dataset or "invalid").upper(), 476, 79, 13, COLORS[1])
    label(" ".join(map(str, app.config)), 590, 79, 16, MUTED)
    box(BOARD, "white", 18)
    game = app.game
    if game:
        for offset in (132, 264):
            pg.draw.line(screen, "#DCE2EC", (32+offset, 154), (32+offset, 524), 2)
            pg.draw.line(screen, "#DCE2EC", (45, 141+offset), (415, 141+offset), 2)
        for i, line in enumerate(LINES):
            hover = SWITCHES[i].collidepoint(mouse)
            if hover or app.config[i]:
                color = COLORS[1] if hover else "#E1E5FF"
                pg.draw.line(screen, color, center(line[0]), center(line[2]), 6)
        for i, player in enumerate(game.board.flat):
            if player:
                mark(screen, player, center(i))
        for line in game.lines:
            pg.draw.line(screen, INK, center(line[0]), center(line[2]), 5)
    else:
        label("Change rules or sample a dataset", *BOARD.center, 16, MUTED, True)
    for i, rect in enumerate(SWITCHES):
        on = app.config[i]
        color = COLORS[-1] if i == 8 else COLORS[1]
        box(rect, TINT[1] if rect.collidepoint(mouse) else "white")
        label(str(i), rect.x+14, rect.centery, 13, MUTED)
        label(LABELS[i], rect.x+42, rect.centery)
        box(pg.Rect(rect.right-58, rect.y+8, 44, 24), color if on else "#BCC5D5")
        pg.draw.circle(screen, "white", (rect.right-(26 if on else 46), rect.centery), 9)
    label("Sample a configuration", 476, 537, 13, MUTED)
    for rect, text in [(RESET, "Restart round")] + [(r, n.title()) for n, r in SAMPLES.items()]:
        box(rect, COLORS[1] if rect.collidepoint(mouse) else INK)
        label(text, *rect.center, 16, "white", True)
    label("Pale lines are active. Changing a rule starts a new round.", 32, 628, 13, MUTED)
    pg.display.flip()


def run():
    pg.display.init()
    pg.font.init()
    screen = pg.display.set_mode((796, 652))
    pg.display.set_caption("Experiment 2B | Rule explorer")
    fonts = {n: pg.font.SysFont("segoeui", n, bold=True) for n in (13, 16, 24, 28)}
    app = Explorer()
    clock = pg.time.Clock()
    while True:
        for event in pg.event.get():
            if event.type == pg.QUIT:
                pg.quit()
                return
            if event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
                app.click(event.pos)
        draw(screen, fonts, app)
        clock.tick(30)


if __name__ == "__main__":
    run()
