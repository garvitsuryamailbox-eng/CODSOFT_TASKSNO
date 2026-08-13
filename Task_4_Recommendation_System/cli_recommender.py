"""
Task 4: Interactive CLI Recommendation System
CodSoft Artificial Intelligence Internship
"""

import sys
from dataset import MOVIES_METADATA, USER_RATINGS
from content_based import ContentBasedRecommender
from collaborative import CollaborativeFilteringRecommender
from hybrid_recommender import HybridRecommender
from evaluation import evaluate_collaborative_model, evaluate_ranking_precision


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
║                CODSOFT AI INTERNSHIP - TASK 4                      ║
║         PERSONALIZED MOVIE RECOMMENDATION SYSTEM                   ║
╚════════════════════════════════════════════════════════════════════╝{Colors.RESET}
{Colors.DIM}• Engine: Content-Based (TF-IDF) + Collaborative (SVD) + Hybrid Engine
• Evaluation: Precision@K, Recall@K, RMSE, MAE Error Metrics{Colors.RESET}
""")


def display_movie_list(movies):
    print(f"\n{Colors.YELLOW}{Colors.BOLD}Available Movies in Knowledge Base:{Colors.RESET}")
    for m in movies:
        genres_str = ", ".join(m["genres"])
        print(f"  [{m['id']:2d}] {Colors.BOLD}{m['title']:<26}{Colors.RESET} ({m['year']}) | Director: {m['director']:<18} | {genres_str}")
    print()


def run_content_based_menu(engine: ContentBasedRecommender):
    print(f"\n{Colors.MAGENTA}{Colors.BOLD}--- Content-Based Movie Recommendations (TF-IDF + Cosine Sim) ---{Colors.RESET}")
    movie_query = input(f"{Colors.CYAN}Enter movie title or ID (e.g. 'Inception' or 1): {Colors.RESET}").strip()
    if not movie_query:
        return

    # Try numeric ID or title
    query_val = int(movie_query) if movie_query.isdigit() else movie_query
    recs = engine.recommend(query_val, top_k=4)

    if not recs:
        print(f"{Colors.RED}Movie not found in catalog. Please check available title list.{Colors.RESET}\n")
        return

    print(f"\n{Colors.GREEN}{Colors.BOLD}Top 4 Recommendations Similar to '{movie_query}':{Colors.RESET}")
    print(f"{'Title':<28} {'Match':<10} {'Year':<6} {'Director':<20} {'Shared Genres'}")
    print("─" * 80)
    for r in recs:
        shared = ", ".join(r["common_genres"])
        print(f"{Colors.BOLD}{r['title']:<28}{Colors.RESET} {Colors.YELLOW}{r['match_percentage']:<10}{Colors.RESET} {r['year']:<6} {r['director']:<20} {shared}")
    print()


def run_collaborative_menu(engine: CollaborativeFilteringRecommender):
    print(f"\n{Colors.MAGENTA}{Colors.BOLD}--- Collaborative Filtering (Matrix Factorization SVD) ---{Colors.RESET}")
    print("Available Sample User Profiles:")
    print("  • User 101: Sci-Fi & Nolan Fan")
    print("  • User 102: Drama, Crime & Classic Cinephile")
    print("  • User 103: Anime & Animation Lover")
    print("  • User 104: Action & Superhero Fan")
    print("  • User 105: Dark Psychological & Thriller Enthusiast")

    uid_str = input(f"\n{Colors.CYAN}Enter User ID (101-105, default 101): {Colors.RESET}").strip()
    uid = int(uid_str) if uid_str.isdigit() else 101

    recs = engine.recommend_for_user(uid, top_k=4, method="svd")
    print(f"\n{Colors.GREEN}{Colors.BOLD}Top Predicted Recommendations for User {uid}:{Colors.RESET}")
    print(f"{'Title':<30} {'Pred Rating':<14} {'Stars':<10} {'Genres'}")
    print("─" * 75)
    for r in recs:
        genres = ", ".join(r["genres"])
        print(f"{Colors.BOLD}{r['title']:<30}{Colors.RESET} {Colors.YELLOW}{r['predicted_rating']}/5.0{Colors.RESET}       {Colors.GREEN}{r['confidence_stars']:<10}{Colors.RESET} {genres}")
    print()


def run_hybrid_menu(engine: HybridRecommender):
    print(f"\n{Colors.MAGENTA}{Colors.BOLD}--- Hybrid Recommender (Content + SVD Blending) ---{Colors.RESET}")
    uid_str = input(f"{Colors.CYAN}Enter User ID (101-105 or 999 for New Cold-Start User): {Colors.RESET}").strip()
    uid = int(uid_str) if uid_str.isdigit() else 101

    recs = engine.recommend(uid, top_k=4)
    user_label = f"User {uid}" if uid in engine.collab_engine.user_ratings else f"New User {uid} (Cold-Start Mode)"
    print(f"\n{Colors.GREEN}{Colors.BOLD}Hybrid Recommendations for {user_label}:{Colors.RESET}")
    print(f"{'Title':<28} {'Hybrid Match':<14} {'Content Score':<15} {'Collab Score':<15} {'Genres'}")
    print("─" * 90)
    for r in recs:
        genres = ", ".join(r["genres"])
        print(f"{Colors.BOLD}{r['title']:<28}{Colors.RESET} {Colors.YELLOW}{r['hybrid_match']}%{Colors.RESET}          {r['content_score']:<15} {r['collab_score']:<15} {genres}")
    print()


def run_benchmark_menu():
    print(f"\n{Colors.MAGENTA}{Colors.BOLD}=== System Evaluation Benchmarks ==={Colors.RESET}")
    print(f"{Colors.DIM}Computing RMSE, MAE, and Top-K Precision/Recall across dataset...{Colors.RESET}\n")

    collab_metrics = evaluate_collaborative_model()
    print(f"{Colors.CYAN}{Colors.BOLD}1. Rating Prediction Error Metrics (Collaborative):{Colors.RESET}")
    for k, v in collab_metrics.items():
        print(f"   • {k:<25}: {Colors.BOLD}{v}{Colors.RESET}")

    print(f"\n{Colors.CYAN}{Colors.BOLD}2. Top-K Information Retrieval Metrics (Content-Based):{Colors.RESET}")
    for k in [1, 2, 3]:
        m = evaluate_ranking_precision(k)
        print(f"   • Top-{k}: Precision = {Colors.BOLD}{m[f'Precision@{k}']}{Colors.RESET}, Recall = {Colors.BOLD}{m[f'Recall@{k}']}{Colors.RESET}, HitRate = {m[f'HitRate@{k}']}")
    print()


def main():
    print_banner()

    content_engine = ContentBasedRecommender(MOVIES_METADATA)
    collab_engine = CollaborativeFilteringRecommender(USER_RATINGS, MOVIES_METADATA)
    hybrid_engine = HybridRecommender(MOVIES_METADATA, USER_RATINGS, alpha=0.45)

    while True:
        print(f"{Colors.YELLOW}{Colors.BOLD}Main Menu:{Colors.RESET}")
        print("  1. List All Movies in Catalog")
        print("  2. Content-Based Recommendation (by Movie Title / TF-IDF)")
        print("  3. Collaborative Filtering (User Profiles / Matrix Factorization SVD)")
        print("  4. Hybrid Recommendation Engine (Weighted Blend + Cold-Start)")
        print("  5. Run Benchmark Evaluation (RMSE, MAE, Precision@K)")
        print("  6. Exit")

        choice = input(f"\n{Colors.CYAN}Enter choice (1-6): {Colors.RESET}").strip()

        if choice == "1":
            display_movie_list(MOVIES_METADATA)
        elif choice == "2":
            run_content_based_menu(content_engine)
        elif choice == "3":
            run_collaborative_menu(collab_engine)
        elif choice == "4":
            run_hybrid_menu(hybrid_engine)
        elif choice == "5":
            run_benchmark_menu()
        elif choice in ["6", "quit", "exit"]:
            print(f"{Colors.CYAN}Thank you for using the Recommendation Engine!{Colors.RESET}")
            break
        else:
            print(f"{Colors.RED}Invalid option. Please enter 1-6.{Colors.RESET}\n")


if __name__ == "__main__":
    main()
