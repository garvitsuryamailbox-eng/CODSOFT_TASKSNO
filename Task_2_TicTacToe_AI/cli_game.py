"""
Task 2: Interactive Terminal Tic-Tac-Toe AI Game
CodSoft Artificial Intelligence Internship
"""

import sys
import time
from tictactoe_engine import TicTacToeBoard
from minimax_agent import MinimaxAgent


class Colors:
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RESET = "\033[0m"


def print_banner():
    print(f"""{Colors.CYAN}{Colors.BOLD}
╔════════════════════════════════════════════════════════════════════╗
║                CODSOFT AI INTERNSHIP - TASK 2                      ║
║          UNBEATABLE TIC-TAC-TOE AI (MINIMAX + ALPHA-BETA)          ║
╚════════════════════════════════════════════════════════════════════╝{Colors.RESET}
{Colors.DIM}• Algorithmic Search: Minimax with Alpha-Beta Pruning
• Mathematical Guarantee: Unbeatable on Hard/Master Mode{Colors.RESET}
""")


def render_board(board: TicTacToeBoard):
    """Renders a styled colored board with position coordinates."""
    symbols = []
    for i, cell in enumerate(board.board):
        if cell == TicTacToeBoard.PLAYER_X:
            symbols.append(f"{Colors.GREEN}{Colors.BOLD}X{Colors.RESET}")
        elif cell == TicTacToeBoard.PLAYER_O:
            symbols.append(f"{Colors.RED}{Colors.BOLD}O{Colors.RESET}")
        else:
            symbols.append(f"{Colors.DIM}{i+1}{Colors.RESET}")

    grid = f"""
       {symbols[0]} │ {symbols[1]} │ {symbols[2]}
      ───┼───┼───
       {symbols[3]} │ {symbols[4]} │ {symbols[5]}
      ───┼───┼───
       {symbols[6]} │ {symbols[7]} │ {symbols[8]}
    """
    print(grid)


def play_game():
    print_banner()

    scores = {"Human": 0, "AI": 0, "Draw": 0}

    while True:
        # Difficulty selection
        print(f"{Colors.YELLOW}{Colors.BOLD}Select AI Difficulty Level:{Colors.RESET}")
        print("  1. Easy       (Random move selection)")
        print("  2. Medium     (Tactical 1-ply search + exploration)")
        print("  3. Unbeatable (Full Minimax + Alpha-Beta Pruning) [Recommended]")

        diff_choice = input(f"{Colors.CYAN}Enter choice (1-3, default 3): {Colors.RESET}").strip()
        difficulty_map = {"1": "easy", "2": "medium", "3": "unbeatable"}
        difficulty = difficulty_map.get(diff_choice, "unbeatable")

        # Player token selection
        print(f"\n{Colors.YELLOW}{Colors.BOLD}Choose your symbol:{Colors.RESET}")
        print("  1. Play as X (You move first)")
        print("  2. Play as O (AI moves first)")
        sym_choice = input(f"{Colors.CYAN}Enter choice (1/2, default 1): {Colors.RESET}").strip()

        if sym_choice == "2":
            human_player = TicTacToeBoard.PLAYER_O
            ai_player = TicTacToeBoard.PLAYER_X
            current_turn = ai_player
        else:
            human_player = TicTacToeBoard.PLAYER_X
            ai_player = TicTacToeBoard.PLAYER_O
            current_turn = human_player

        board = TicTacToeBoard()
        agent = MinimaxAgent(ai_player=ai_player, difficulty=difficulty)

        print(f"\n{Colors.GREEN}Game Started! You are playing as '{human_player}'. Difficulty: {difficulty.upper()}{Colors.RESET}")
        render_board(board)

        while not board.is_terminal():
            if current_turn == human_player:
                # Human move
                valid_move = False
                while not valid_move:
                    try:
                        pos_str = input(f"{Colors.YELLOW}Your Move [1-9]: {Colors.RESET}").strip()
                        if pos_str.lower() in ["quit", "exit"]:
                            return
                        pos = int(pos_str) - 1
                        if pos in board.get_available_moves():
                            board.make_move(pos, human_player)
                            valid_move = True
                        else:
                            print(f"{Colors.RED}Cell already occupied or invalid. Choose from: {[m+1 for m in board.get_available_moves()]}{Colors.RESET}")
                    except ValueError:
                        print(f"{Colors.RED}Please enter an integer between 1 and 9.{Colors.RESET}")
                current_turn = ai_player
            else:
                # AI move
                print(f"{Colors.MAGENTA}AI is calculating optimal move...{Colors.RESET}")
                move, diagnostics = agent.get_best_move(board)
                board.make_move(move, ai_player)

                print(f"{Colors.MAGENTA}🤖 AI chose cell {move+1} "
                      f"(Evaluated {diagnostics.get('nodes_evaluated', 1)} states, "
                      f"Pruned: {diagnostics.get('pruned_branches', 0)}, "
                      f"Time: {diagnostics.get('elapsed_ms', 0)}ms){Colors.RESET}")
                current_turn = human_player

            render_board(board)

        # Game finished
        winner = board.check_winner()
        if winner == human_player:
            print(f"\n{Colors.GREEN}{Colors.BOLD}🎉 Congratulations! You won!{Colors.RESET}")
            scores["Human"] += 1
        elif winner == ai_player:
            print(f"\n{Colors.RED}{Colors.BOLD}🤖 AI Wins! Game theory prevails.{Colors.RESET}")
            scores["AI"] += 1
        else:
            print(f"\n{Colors.YELLOW}{Colors.BOLD}🤝 It's a Draw! Well played!{Colors.RESET}")
            scores["Draw"] += 1

        print(f"\n{Colors.CYAN}{Colors.BOLD}=== Match Statistics ==={Colors.RESET}")
        print(f"  Human Wins: {scores['Human']} | AI Wins: {scores['AI']} | Draws: {scores['Draw']}\n")

        again = input("Play another round? (y/n, default y): ").strip().lower()
        if again == "n":
            print(f"{Colors.CYAN}Thank you for playing!{Colors.RESET}")
            break


if __name__ == "__main__":
    play_game()
