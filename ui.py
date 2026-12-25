"""Run with python ui.py. Scores last until the window closes."""
from math import log2

import pygame as pg
from match import Match

SIZE = (480, 700)
BOARD = pg.Rect(36, 220, 408, 408)
RESTART = pg.Rect(36, 640, 408, 46)
SHORT_RESTART = pg.Rect(302, 640, 142, 46)
TRACK = pg.Rect(46, 675, 224, 6)
MODES = ("Human vs Human", "Human vs Random", "Random vs Random")
TABS = [pg.Rect(18 + i * 149, 57, 146, 36) for i in range(3)]
INK, MUTED, PAPER = "#192645", "#586680", "#F2F5FA"
COLORS = {1: "#4655D6", -1: "#BD4430", 0: MUTED}
TINT = {1: "#E3E7FF", -1: "#FFE6DC", 0: "#E1E7F0"}
NAMES = {1: "X", -1: "O"}
CELL = BOARD.width // 3


def human_move(board, event):
    if event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
        if BOARD.collidepoint(event.pos):
            x, y = event.pos
            return (y - BOARD.top) // CELL, (x - BOARD.left) // CELL
    return None


class Game(Match):
    def __init__(self, agent=None):
        self.agent = agent
        self.tabs = TABS.copy()
        self.modes = MODES
        self.mode = 0
        if agent is not None:
            self.tabs.append(pg.Rect(316, 12, 146, 36))
            self.agent_name = type(agent).__name__
            self.modes += ("Human vs " + self.agent_name.removesuffix("Agent"),)
            self.mode = 3
        self.speed = 2.0
        self.dragging = False
        super().__init__()
        self.scoreboards = [self.scores.copy() for _ in self.tabs]
        self.scores = self.scoreboards[self.mode]

    def restart(self):
        super().restart()
        self.last_move = pg.time.get_ticks()

    @property
    def human_turn(self):
        return self.mode == 0 or (self.mode in (1, 3) and self.turn == 1)

    @property
    def button(self):
        return SHORT_RESTART if self.mode == 2 else RESTART

    def set_speed(self, x):
        fraction = max(0, min(1, (x - TRACK.left) / TRACK.width))
        self.speed = 0.5 * 2 ** (5 * fraction)

    def handle(self, event):
        if event.type in (pg.MOUSEBUTTONUP, pg.WINDOWFOCUSLOST):
            self.dragging = False
        if event.type == pg.MOUSEMOTION and self.dragging:
            self.set_speed(event.pos[0])
        if event.type != pg.MOUSEBUTTONDOWN or event.button != 1:
            return
        for index, tab in enumerate(self.tabs):
            if tab.collidepoint(event.pos):
                if self.mode != index:
                    self.mode = index
                    self.scores = self.scoreboards[index]
                    self.restart()
                return
        if self.button.collidepoint(event.pos):
            self.restart()
        elif self.mode == 2 and TRACK.inflate(24, 26).collidepoint(event.pos):
            self.dragging = True
            self.set_speed(event.pos[0])
        elif self.human_turn and self.result is None:
            move = human_move(self.board, event)
            if move is not None:
                self.play(*move)
                self.last_move = pg.time.get_ticks()

    def update(self, now):
        if self.result is not None or self.human_turn:
            return
        delay = 1000 / self.speed if self.mode == 2 else 450
        if now - self.last_move >= delay:
            if self.mode == 3:
                self.play(*self.agent.choose_move(self.board, self.turn))
            else:
                self.random_move()
            self.last_move = now


def winning_lines(match):
    """Locate the cells to highlight after the rules confirm a win."""
    if not match.result:
        return []
    rows = [[(r, c) for c in range(3)] for r in range(3)]
    cols = [[(r, c) for r in range(3)] for c in range(3)]
    diagonals = [[(i, i) for i in range(3)], [(i, 2-i) for i in range(3)]]
    return [line for line in rows + cols + diagonals
            if all(match.board[pos] == match.result for pos in line)]


def center(row, col):
    return BOARD.left + CELL * col + CELL // 2, BOARD.top + CELL * row + CELL // 2


def mark(surface, player, pos):
    # Draw at double resolution for smooth curves and rounded strokes.
    icon = pg.Surface((96 * 2, 96 * 2), pg.SRCALPHA)
    color = COLORS[player]
    if player == 1:
        for a, b in [((38, 38), (154, 154)), ((38, 154), (154, 38))]:
            pg.draw.line(icon, color, a, b, 28)
            for point in (a, b):
                pg.draw.circle(icon, color, point, 10)
    else:
        pg.draw.circle(icon, color, (96, 96), 84, 20)
    surface.blit(pg.transform.smoothscale(icon, (96, 96)), (pos[0]-48, pos[1]-48))


def draw(screen, match, fonts):
    def text(value, size, color, x, y):
        label = fonts[size].render(str(value), True, color)
        screen.blit(label, label.get_rect(center=(x, y)))

    screen.fill(PAPER)
    text("Tic Tac Toe", 32, INK, 115 if match.agent is not None else 240, 30)
    for i, tab in enumerate(match.tabs):
        active = i == match.mode
        pg.draw.rect(screen, INK if active else TINT[0], tab, border_radius=10)
        text(match.modes[i], 13, "white" if active else MUTED, *tab.center)
    for i, (player, label) in enumerate([(1, "X wins"), (0, "Draws"), (-1, "O wins")]):
        x = 100 + i * 140
        pg.draw.rect(screen, TINT[player], (x-64, 104, 128, 64), border_radius=14)
        text(label, 14, COLORS[player], x, 120)
        text(match.scores[player], 24, INK, x, 146)

    if match.result is None:
        message = f"{NAMES[match.turn]}'s turn"
        if match.mode in (1, 3):
            opponent = "Random" if match.mode == 1 else match.agent_name
            message = "Your turn (X)" if match.human_turn else f"{opponent}'s turn (O)"
        color = COLORS[match.turn]
    elif match.result == 0:
        message, color = "It's a draw!", MUTED
    else:
        message, color = f"{NAMES[match.result]} wins!", COLORS[match.result]
    text(message, 22, color, 240, 193)

    mouse = pg.mouse.get_pos()
    lines = winning_lines(match)
    pg.draw.rect(screen, "white", BOARD, border_radius=20)
    for row in range(3):
        for col in range(3):
            x, y = center(row, col)
            tile = pg.Rect(x-64, y-64, 128, 128)
            player = match.board[row, col]
            if any((row, col) in line for line in lines):
                pg.draw.rect(screen, TINT[player], tile, border_radius=16)
            elif match.human_turn and match.result is None and not player and tile.collidepoint(mouse):
                pg.draw.rect(screen, PAPER, tile, border_radius=16)
            if player:
                mark(screen, player, (x, y))
    for i in (1, 2):
        x, y = BOARD.left + i * CELL, BOARD.top + i * CELL
        pg.draw.line(screen, "#DCE2EC", (x, BOARD.top+14), (x, BOARD.bottom-14), 2)
        pg.draw.line(screen, "#DCE2EC", (BOARD.left+14, y), (BOARD.right-14, y), 2)
    for line in lines:
        pg.draw.line(screen, color, center(*line[0]), center(*line[-1]), 5)

    if match.mode == 2:
        text(f"Speed   {match.speed:.1f} moves/s", 14, MUTED, TRACK.centerx, 651)
        knob = TRACK.left + round(TRACK.width * log2(match.speed / 0.5) / 5)
        pg.draw.rect(screen, "#CBD3E3", TRACK, border_radius=3)
        pg.draw.line(screen, COLORS[1], TRACK.midleft, (knob, TRACK.centery), 6)
        pg.draw.circle(screen, COLORS[1], (knob, TRACK.centery), 10)
        pg.draw.circle(screen, "white", (knob, TRACK.centery), 4)
    button_color = "#344770" if match.button.collidepoint(mouse) else INK
    pg.draw.rect(screen, button_color, match.button, border_radius=14)
    text("Restart round" if match.result is None else "Play again", 18, "white", *match.button.center)
    pg.display.flip()


def run(agent=None):
    pg.display.init()
    pg.font.init()
    screen = pg.display.set_mode(SIZE)
    pg.display.set_caption("Tic Tac Toe  |  Local play")
    fonts = {size: pg.font.SysFont("segoeui", size, bold=True)
             for size in (13, 14, 18, 22, 24, 32)}
    match = Game(agent)
    clock = pg.time.Clock()
    while True:
        for event in pg.event.get():
            if event.type == pg.QUIT:
                pg.quit()
                return
            match.handle(event)
        match.update(pg.time.get_ticks())
        draw(screen, match, fonts)
        clock.tick(60)


if __name__ == "__main__":
    run()
