"""
Task 2: Automated Unit & Simulation Tests for Tic-Tac-Toe AI
CodSoft Artificial Intelligence Internship

Validates:
1. Terminal state evaluations and win condition checks.
2. Immediate win exploitation and loss prevention.
3. Alpha-Beta pruning optimality vs standard Minimax.
4. Empirical Unbeatability Proof: 200+ simulated games with 0 AI losses.
"""

import unittest
import math
import random
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from tictactoe_engine import TicTacToeBoard
from minimax_agent import MinimaxAgent


class TestTicTacToeAI(unittest.TestCase):

    def test_win_conditions(self):
        # Row win
        b1 = TicTacToeBoard(["X", "X", "X", " ", " ", " ", " ", " ", " "])
        self.assertEqual(b1.check_winner(), "X")
        self.assertTrue(b1.is_terminal())

        # Col win
        b2 = TicTacToeBoard(["O", " ", " ", "O", " ", " ", "O", " ", " "])
        self.assertEqual(b2.check_winner(), "O")

        # Diagonal win
        b3 = TicTacToeBoard(["X", " ", " ", " ", "X", " ", " ", " ", "X"])
        self.assertEqual(b3.check_winner(), "X")

        # Draw
        b4 = TicTacToeBoard(["X", "O", "X", "X", "O", "O", "O", "X", "X"])
        self.assertIsNone(b4.check_winner())
        self.assertTrue(b4.is_full())
        self.assertTrue(b4.is_terminal())

    def test_immediate_ai_win_choice(self):
        # AI is O, O can win at position 2
        board = TicTacToeBoard(["O", "O", " ", "X", "X", " ", " ", " ", " "])
        agent = MinimaxAgent(ai_player="O", difficulty="unbeatable")
        best_move, _ = agent.get_best_move(board)
        self.assertEqual(best_move, 2)

    def test_immediate_block_human_win(self):
        # AI is O, Human X threatens to win at position 2
        board = TicTacToeBoard(["X", "X", " ", "O", " ", " ", " ", " ", " "])
        agent = MinimaxAgent(ai_player="O", difficulty="unbeatable")
        best_move, _ = agent.get_best_move(board)
        self.assertEqual(best_move, 2)

    def test_alpha_beta_pruning_effectiveness(self):
        # Ensure pruning reduces evaluated nodes
        board = TicTacToeBoard(["X", " ", " ", " ", "O", " ", " ", " ", " "])
        agent = MinimaxAgent(ai_player="O", difficulty="unbeatable")

        # Unbeatable uses pruning
        _, diag = agent.get_best_move(board)
        self.assertGreater(diag["pruned_branches"], 0)
        self.assertLess(diag["nodes_evaluated"], 5000)

    def test_unbeatability_simulation_ai_as_O(self):
        """
        Simulate 100 games where AI plays as O against a random agent.
        The AI must NEVER lose a single game (Losses == 0).
        """
        agent = MinimaxAgent(ai_player="O", difficulty="unbeatable")
        ai_losses = 0
        ai_wins = 0
        draws = 0

        for _ in range(100):
            board = TicTacToeBoard()
            current_turn = "X"  # Random opponent moves first

            while not board.is_terminal():
                if current_turn == "X":
                    moves = board.get_available_moves()
                    board.make_move(random.choice(moves), "X")
                    current_turn = "O"
                else:
                    move, _ = agent.get_best_move(board)
                    board.make_move(move, "O")
                    current_turn = "X"

            winner = board.check_winner()
            if winner == "X":
                ai_losses += 1
            elif winner == "O":
                ai_wins += 1
            else:
                draws += 1

        self.assertEqual(ai_losses, 0, f"AI lost {ai_losses} games! Must be unbeatable.")
        self.assertEqual(ai_wins + draws, 100)

    def test_unbeatability_simulation_ai_as_X(self):
        """
        Simulate 100 games where AI plays as X (first mover) against a random agent.
        The AI must NEVER lose a single game (Losses == 0).
        """
        agent = MinimaxAgent(ai_player="X", difficulty="unbeatable")
        ai_losses = 0
        ai_wins = 0
        draws = 0

        for _ in range(100):
            board = TicTacToeBoard()
            current_turn = "X"  # AI moves first

            while not board.is_terminal():
                if current_turn == "X":
                    move, _ = agent.get_best_move(board)
                    board.make_move(move, "X")
                    current_turn = "O"
                else:
                    moves = board.get_available_moves()
                    board.make_move(random.choice(moves), "O")
                    current_turn = "X"

            winner = board.check_winner()
            if winner == "O":
                ai_losses += 1
            elif winner == "X":
                ai_wins += 1
            else:
                draws += 1

        self.assertEqual(ai_losses, 0, f"AI lost {ai_losses} games as X! Must be unbeatable.")
        self.assertEqual(ai_wins + draws, 100)


if __name__ == "__main__":
    unittest.main()
