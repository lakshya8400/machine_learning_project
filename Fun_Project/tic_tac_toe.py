"""Tic-Tac-Toe Game.

Two-player Tic-Tac-Toe on a 3x3 board.
Uses: input/print, if-else (win/draw/valid-move checks), 3x3 matrix.
"""


def print_board(board):
    print("\n  0   1   2")
    for i, row in enumerate(board):
        print(f"{i} " + " | ".join(row))
        if i < 2:
            print("  ---------")


def check_winner(board, player):
    # rows and columns
    for i in range(3):
        if all(board[i][j] == player for j in range(3)):
            return True
        if all(board[j][i] == player for j in range(3)):
            return True
    # diagonals
    if all(board[i][i] == player for i in range(3)):
        return True
    if all(board[i][2 - i] == player for i in range(3)):
        return True
    return False


def main():
    print("=" * 50)
    print("TIC-TAC-TOE")
    print("=" * 50)

    board = [[" " for _ in range(3)] for _ in range(3)]
    players = ["X", "O"]
    turn = 0
    moves = 0

    while moves < 9:
        player = players[turn % 2]
        print_board(board)
        print(f"\nPlayer {player}'s turn.")

        try:
            row = int(input("Enter row (0-2): "))
            col = int(input("Enter col (0-2): "))
        except ValueError:
            print("Enter valid numbers.")
            continue

        if row not in range(3) or col not in range(3):
            print("Out of range. Use 0, 1, or 2.")
            continue
        if board[row][col] != " ":
            print("That cell is already taken.")
            continue

        board[row][col] = player
        moves += 1

        if check_winner(board, player):
            print_board(board)
            print(f"\n🎉 Player {player} wins!")
            return

        turn += 1

    print_board(board)
    print("\nIt's a draw!")


if __name__ == "__main__":
    main()
