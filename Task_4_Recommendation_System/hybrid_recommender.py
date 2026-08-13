"""
Task 4: Hybrid Movie Recommendation Engine
CodSoft Artificial Intelligence Internship

Combines Content-Based Similarity and Collaborative Matrix Factorization
with Cold-Start Handling and Configurable Blending Weights.
"""

from typing import List, Dict, Any, Optional
from dataset import MOVIES_METADATA, USER_RATINGS
from content_based import ContentBasedRecommender
from collaborative import CollaborativeFilteringRecommender


class HybridRecommender:
    """
    Blends Content-Based and Collaborative Filtering into a unified hybrid score:
    Score_hybrid = alpha * Content_Score + (1 - alpha) * Collab_Score
    """

    def __init__(
        self,
        movies: Optional[List[Dict[str, Any]]] = None,
        ratings: Optional[List[Dict[str, Any]]] = None,
        alpha: float = 0.45
    ):
        self.movies = movies if movies is not None else MOVIES_METADATA
        self.ratings = ratings if ratings is not None else USER_RATINGS
        self.alpha = alpha  # Weight on Content-Based (1-alpha on Collaborative)

        self.movie_map = {m["id"]: m for m in self.movies}
        self.content_engine = ContentBasedRecommender(self.movies)
        self.collab_engine = CollaborativeFilteringRecommender(self.ratings, self.movies)

    def _get_user_content_profile_score(self, user_id: int, target_movie_id: int) -> float:
        """
        Calculates similarity of target_movie_id against the user's top-rated movies.
        """
        user_history = self.collab_engine.user_ratings.get(user_id, {})
        if not user_history:
            return 0.5  # Neutral baseline for cold-start

        # Filter movies the user liked (rating >= 4.0)
        liked_movies = [mid for mid, r in user_history.items() if r >= 3.5]
        if not liked_movies:
            liked_movies = list(user_history.keys())

        sim_sum = 0.0
        weight_sum = 0.0
        for mid in liked_movies:
            weight = user_history[mid]
            sim = self.content_engine.get_similarity(mid, target_movie_id)
            sim_sum += sim * weight
            weight_sum += weight

        if weight_sum == 0:
            return 0.0

        # Returns normalized score in [0.0, 1.0]
        return min(1.0, sim_sum / weight_sum)

    def recommend(self, user_id: int, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Generates Top-K hybrid recommendations for a user.
        """
        user_rated_ids = set(self.collab_engine.user_ratings.get(user_id, {}).keys())
        candidate_movies = [m for m in self.movies if m["id"] not in user_rated_ids]

        if not candidate_movies:
            candidate_movies = self.movies

        hybrid_scores = []
        is_cold_start = user_id not in self.collab_engine.user_ratings

        for movie in candidate_movies:
            mid = movie["id"]

            # 1. Content component [0 to 1]
            content_score = self._get_user_content_profile_score(user_id, mid)

            # 2. Collaborative component [normalized from (1-5) scale to (0-1)]
            raw_collab = self.collab_engine.predict_rating_svd(user_id, mid)
            collab_score = (raw_collab - 1.0) / 4.0

            # 3. Hybrid blend
            if is_cold_start:
                # Rely purely on content / metadata
                final_score = content_score
            else:
                final_score = (self.alpha * content_score) + ((1.0 - self.alpha) * collab_score)

            hybrid_scores.append({
                "id": mid,
                "title": movie["title"],
                "year": movie["year"],
                "genres": movie["genres"],
                "director": movie["director"],
                "content_score": round(content_score, 3),
                "collab_score": round(collab_score, 3),
                "predicted_stars": round(1.0 + (final_score * 4.0), 2),
                "hybrid_match": round(final_score * 100, 1)
            })

        hybrid_scores.sort(key=lambda x: x["hybrid_match"], reverse=True)
        return hybrid_scores[:top_k]
