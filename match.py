import main as rules


class Match:
    def __init__(self):
        self.scores = {1: 0, -1: 0, 0: 0}
        self.restart()

    def restart(self):
        self.board = rules.board.copy()
        self.turn = 1
        self.result = None  # 0 means draw, 1 and -1 identify the winner

    def play(self, row, col):
        if self.result is not None or not rules.make_move(self.board, row, col, self.turn):
            return
        if rules.check_victory(self.board, self.turn):
            self.result = self.turn
        elif rules.check_tie(self.board):
            self.result = 0
        else:
            self.turn *= -1
            return
        self.scores[self.result] += 1

    def random_move(self):
        if self.result is None:
            self.play(*rules.choose_move(self.board, self.turn))
