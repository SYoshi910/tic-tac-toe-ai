"""Play the supervised Model B using the existing locked rule explorer."""
from pathlib import Path

import pygame as pg

from experiment2b.play import BOARD, Explorer, draw
from .network import Supervised

CHECKPOINT = Path(__file__).resolve().parents[1] / "runs/2b4-full/epoch_010/B.npz"


class Match(Explorer):
    def __init__(self):
        self.model = Supervised.load(CHECKPOINT)
        self.reply_at = None
        super().__init__()

    def select(self, config):
        self.reply_at = None
        super().select(config)

    def click(self, pos):
        if BOARD.collidepoint(pos) and self.reply_at is not None:
            return
        super().click(pos)
        if self.game and self.game.result is None and self.game.turn == -1:
            self.reply_at = pg.time.get_ticks() + 400

    def update(self, now):
        if self.reply_at is not None and now >= self.reply_at:
            self.reply_at = None
            self.game.play(*self.model.choose_move(self.game.board, -1, self.config))

    def status(self):
        if not self.game or self.game.result == 0:
            return super().status()
        if self.game.result is not None:
            return "You win!" if self.game.result == 1 else "Model B wins"
        return "Your turn (X)" if self.game.turn == 1 else "Model B's turn (O)"


def run():
    app = Match()
    pg.display.init()
    pg.font.init()
    pg.display.set_caption("2B.4 | You (X) vs supervised Model B (O) | Epoch 10")
    screen = pg.display.set_mode((796, 652))
    fonts = {n: pg.font.SysFont("segoeui", n, bold=True) for n in (13, 16, 24, 28)}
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
    run()
