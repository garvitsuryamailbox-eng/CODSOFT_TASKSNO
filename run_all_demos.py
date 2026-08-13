"""
Master Runner for CodSoft Artificial Intelligence Internship Tasks
Runs automated tests and interactive demos across all completed tasks.
"""

import os
import sys
import subprocess


class Colors:
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    MAGENTA = "\033[95m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RESET = "\033[0m"


def print_banner():
    print(f"""{Colors.CYAN}{Colors.BOLD}
╔════════════════════════════════════════════════════════════════════╗
║             CODSOFT ARTIFICIAL INTELLIGENCE INTERNSHIP             ║
║               MASTER PROJECT LAUNCHER & TEST RUNNER                ║
╚════════════════════════════════════════════════════════════════════╝{Colors.RESET}
{Colors.DIM}Author: AI Developer | CodSoft Internship Submission Suite{Colors.RESET}
""")


def run_all_tests():
    print(f"\n{Colors.MAGENTA}{Colors.BOLD}=== RUNNING ALL UNIT TEST SUITES ==={Colors.RESET}\n")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    tasks = [
        ("Task 1: Rule-Based Chatbot", os.path.join(base_dir, "Task_1_Rule_Based_Chatbot", "test_chatbot.py")),
        ("Task 2: Tic-Tac-Toe AI (Minimax)", os.path.join(base_dir, "Task_2_TicTacToe_AI", "test_tictactoe.py")),
        ("Task 4: Movie Recommendation System", os.path.join(base_dir, "Task_4_Recommendation_System", "test_recommender.py"))
    ]

    all_passed = True
    for name, test_file in tasks:
        print(f"{Colors.YELLOW}► Testing {name}...{Colors.RESET}")
        result = subprocess.run([sys.executable, test_file], cwd=os.path.dirname(test_file))
        if result.returncode == 0:
            print(f"{Colors.GREEN}✓ {name} PASSED{Colors.RESET}\n")
        else:
            print(f"{Colors.RED}✗ {name} FAILED{Colors.RESET}\n")
            all_passed = False

    if all_passed:
        print(f"{Colors.GREEN}{Colors.BOLD}🎉 ALL 3 TASKS PASSED ALL UNIT TESTS SUCCESSFULLY!{Colors.RESET}\n")
    else:
        print(f"{Colors.RED}{Colors.BOLD}Some tests encountered failures.{Colors.RESET}\n")


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    while True:
        print_banner()
        print(f"{Colors.YELLOW}{Colors.BOLD}Select an Option to Launch:{Colors.RESET}")
        print("  1. Run All Automated Unit Tests (Verify All 3 Tasks)")
        print("  2. Launch Task 1: Rule-Based Chatbot CLI")
        print("  3. Launch Task 2: Tic-Tac-Toe AI (Minimax) CLI")
        print("  4. Launch Task 4: Movie Recommendation System CLI")
        print("  5. Exit")

        choice = input(f"\n{Colors.CYAN}Enter selection (1-5): {Colors.RESET}").strip()

        if choice == "1":
            run_all_tests()
            input(f"{Colors.DIM}Press Enter to return to main menu...{Colors.RESET}")
        elif choice == "2":
            script = os.path.join(base_dir, "Task_1_Rule_Based_Chatbot", "cli_chat.py")
            subprocess.run([sys.executable, script], cwd=os.path.dirname(script))
        elif choice == "3":
            script = os.path.join(base_dir, "Task_2_TicTacToe_AI", "cli_game.py")
            subprocess.run([sys.executable, script], cwd=os.path.dirname(script))
        elif choice == "4":
            script = os.path.join(base_dir, "Task_4_Recommendation_System", "cli_recommender.py")
            subprocess.run([sys.executable, script], cwd=os.path.dirname(script))
        elif choice in ["5", "quit", "exit"]:
            print(f"{Colors.CYAN}Exiting launcher. Good luck with your internship submission!{Colors.RESET}")
            break


if __name__ == "__main__":
    main()
