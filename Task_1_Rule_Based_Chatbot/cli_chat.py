"""
Task 1: Interactive Terminal Interface for Rule-Based Chatbot
CodSoft Artificial Intelligence Internship
"""

import sys
import time
from chatbot_engine import RuleBasedChatbot


class Colors:
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    MAGENTA = "\033[95m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RESET = "\033[0m"


def type_print(text: str, delay: float = 0.01) -> None:
    """Simulates realistic streaming typing animation."""
    for char in text:
        sys.stdout.write(char)
        sys.stdout.flush()
        time.sleep(delay)
    print()


def print_banner(bot: RuleBasedChatbot) -> None:
    banner = f"""
{Colors.CYAN}{Colors.BOLD}╔════════════════════════════════════════════════════════════════════╗
║                CODSOFT AI INTERNSHIP - TASK 1                      ║
║         RULE-BASED CONVERSATIONAL AI CHATBOT ENGINE                ║
╚════════════════════════════════════════════════════════════════════╝{Colors.RESET}
{Colors.DIM}• Engine: Regex Pattern Matcher + Context Flow + Entity Extraction
• Special Commands: /help, /stats, /context, /history, /reset, /quit{Colors.RESET}
"""
    print(banner)


def run_cli():
    bot = RuleBasedChatbot()
    print_banner(bot)

    # Initial greeting
    initial_greeting = bot.respond("hello")
    print(f"{Colors.GREEN}{Colors.BOLD}{bot.bot_name}:{Colors.RESET} ", end="")
    type_print(initial_greeting)
    print()

    while True:
        try:
            user_input = input(f"{Colors.YELLOW}{Colors.BOLD}You > {Colors.RESET}").strip()
            if not user_input:
                continue

            # Command handling
            cmd = user_input.lower()
            if cmd in ["/quit", "exit", "quit", ":q"]:
                farewell = bot.respond("goodbye")
                print(f"{Colors.GREEN}{Colors.BOLD}{bot.bot_name}:{Colors.RESET} {farewell}")
                break

            elif cmd == "/help":
                print(f"\n{Colors.CYAN}{Colors.BOLD}Available System Commands:{Colors.RESET}")
                print("  /stats    - Display conversation sentiment & turn statistics")
                print("  /context  - View current state machine context & stored entities")
                print("  /history  - Display message transcript")
                print("  /reset    - Reset conversation state and memory")
                print("  /quit     - End session\n")
                continue

            elif cmd == "/stats":
                stats = bot.get_stats()
                print(f"\n{Colors.MAGENTA}{Colors.BOLD}=== Session Analytics ==={Colors.RESET}")
                print(f"  • Total Dialogue Turns: {stats['total_turns']}")
                print(f"  • Active Context:       {stats['current_context']}")
                print(f"  • Stored Entities:      {stats['extracted_entities']}")
                print(f"  • Sentiment Breakdown:  {stats['sentiment_breakdown']}\n")
                continue

            elif cmd == "/context":
                print(f"\n{Colors.MAGENTA}Active Context State: [{bot.current_context}] | Entities: {bot.entities}{Colors.RESET}\n")
                continue

            elif cmd == "/history":
                print(f"\n{Colors.MAGENTA}{Colors.BOLD}=== Chat History Transcript ==={Colors.RESET}")
                for idx, turn in enumerate(bot.history, 1):
                    print(f"  [{idx}] [{turn['sentiment'].upper()}] Intent: {turn['intent']}")
                    print(f"      User: {turn['user']}")
                    print(f"      Bot : {turn['bot']}")
                print()
                continue

            elif cmd == "/reset":
                bot.reset_conversation()
                print(f"\n{Colors.RED}🔄 Conversation state and context reset.{Colors.RESET}\n")
                continue

            # Generate and print response
            response = bot.respond(user_input)
            sentiment = bot.sentiment_history[-1] if bot.sentiment_history else "neutral"

            print(f"{Colors.GREEN}{Colors.BOLD}{bot.bot_name}:{Colors.RESET} ", end="")
            type_print(response)
            print(f"{Colors.DIM}  [State: {bot.current_context} | Sentiment: {sentiment}]{Colors.RESET}\n")

        except (KeyboardInterrupt, EOFError):
            print(f"\n{Colors.CYAN}Exiting chatbot session. Goodbye!{Colors.RESET}")
            break


if __name__ == "__main__":
    run_cli()
