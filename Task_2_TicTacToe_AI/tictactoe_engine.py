"""
Task 2: Tic-Tac-Toe Game Engine
CodSoft Artificial Intelligence Internship

Provides immutable/mutable board state representation, win condition detection,
utility evaluations, and state transition logic.
"""

from typing import List, Optional, Tuple


class TicTacToeBoard:
    """Represents a 3x3 Tic-Tac-Toe game board."""

    EMPTY = " "
    PLAYER_X = "X"
    PLAYER_O = "O"

    WINNING_COMBINATIONS = [
        # Rows
        (0, 1, 2), (3, 4, 5), (6, 7, 8),
        # Columns
        (0, 3, 6), (1, 4, 7), (2, 5, 8),
        # Diagonals
        (0, 4, 8), (2, 4, 6)
    ]

    def __init__(self, board_state: Optional[List[str]] = None):
        if board_state:
            self.board = list(board_state)
        else:
            self.board = [self.EMPTY] * 9

    def get_available_moves(self) -> List[int]:
        """Returns list of 0-indexed vacant cell positions."""
        return [i for i, cell in enumerate(self.board) if cell == self.EMPTY]

    def make_move(self, position: int, player: str) -> bool:
        """Applies a move to the board. Returns True if valid, False otherwise."""
        if 0 <= position < 9 and self.board[position] == self.EMPTY:
            self.board[position] = player
            return True
        return False

    def undo_move(self, position: int) -> None:
        """Reverts a move at the specified position."""
        if 0 <= position < 9:
            self.board[position] = self.EMPTY

    def check_winner(self) -> Optional[str]:
        """
        Checks if either player has won.
        Returns 'X', 'O', or None.
        """
        for a, b, c in self.WINNING_COMBINATIONS:
            if self.board[a] != self.EMPTY and self.board[a] == self.board[b] == self.board[c]:
                return self.board[a]
        return None

    def is_full(self) -> bool:
        """Returns True if no empty spaces remain."""
        return self.EMPTY not in self.board

    def is_terminal(self) -> bool:
        """Returns True if the game is over (won or drawn)."""
        return self.check_winner() is not None or self.is_full()

    def get_winner_line(self) -> Optional[Tuple[int, int, int]]:
        """Returns the winning combination indices if a player won."""
        for combo in self.WINNING_COMBINATIONS:
            a, b, c = combo
            if self.board[a] != self.EMPTY and self.board[a] == self.board[b] == self.board[c]:
                return combo
        return None

    def clone(self) -> 'TicTacToeBoard':
        """Creates a deep copy of the current board."""
        return TicTacToeBoard(self.board)

    def display_grid(self) -> str:
        """Renders formatted ASCII representation of the board."""
        lines = []
        for i in range(0, 9, 3):
            cells = [self.board[i+j] if self.board[i+j] != self.EMPTY else str(i+j+1) for j in range(3)]
            lines.append(f"  {cells[0]} | {cells[1]} | {cells[2]} ")
            if i < 6:
                lines.append(" ───┼───┼───")
        return "\n".join(lines)
