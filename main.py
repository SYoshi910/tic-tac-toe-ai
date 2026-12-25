import numpy as np
import random 
board = np.zeros((3, 3), dtype=int)


def make_move(board, row, col, player):
    if not board[row][col]:
        board[row][col] = player
        return True
    return False


def check_victory(board, player):
    if player == 0:
        return False

    for i in range(3):
        if all(board[i, :] == player) or all(board[:, i] == player):
            return True

    return all(board.diagonal() == player) or all(np.fliplr(board).diagonal() == player)


def check_tie(board):
    if 0 in board:
        return False
    return not check_victory(board, 1) and not check_victory(board, -1)

def choose_move(board, player):
    legal = np.argwhere(board == 0)
    return tuple(random.choice(legal))

if __name__ == "__main__":
    print(board)
    print(make_move(board, 0, 1, 1))
    print(make_move(board, 0, 1, -1))
    print(make_move(board, 2, 2, -1))
    print(board)
