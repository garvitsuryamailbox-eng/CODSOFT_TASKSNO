"""
Task 4: Collaborative Filtering & Matrix Factorization Recommender
CodSoft Artificial Intelligence Internship

Features:
- User-Based Collaborative Filtering (Pearson Correlation / Centered Cosine)
- Item-Based Collaborative Filtering
- Matrix Factorization (Regularized Funk-SVD with Stochastic Gradient Descent)
- Rating Prediction & Top-K Item Generation
"""

import math
import random
from typing import List, Dict, Any, Tuple, Optional
from dataset import USER_RATINGS, MOVIES_METADATA


class CollaborativeFilteringRecommender:
    """
    Collaborative filtering engine implementing User-User, Item-Item,
    and Matrix Factorization (SVD) methods.
    """

    def __init__(
        self,
        ratings: Optional[List[Dict[str, Any]]] = None,
        movies: Optional[List[Dict[str, Any]]] = None,
        latent_factors: int = 4,
        learning_rate: float = 0.01,
        regularization: float = 0.02,
        epochs: int = 150
    ):
        self.ratings = ratings if ratings is not None else USER_RATINGS
        self.movies = movies if movies is not None else MOVIES_METADATA
        self.movie_map = {m["id"]: m for m in self.movies}

        self.k_factors = latent_factors
        self.lr = learning_rate
        self.reg = regularization
        self.epochs = epochs

        # User and Item Index Maps
        self.user_ids = sorted(list(set(r["user_id"] for r in self.ratings)))
        self.movie_ids = sorted(list(set(r["movie_id"] for r in self.ratings)))
        self.user_to_idx = {uid: i for i, uid in enumerate(self.user_ids)}
        self.movie_to_idx = {mid: i for i, mid in enumerate(self.movie_ids)}

        # Build User-Item sparse dictionary: user_id -> {movie_id: rating}
        self.user_ratings: Dict[int, Dict[int, float]] = {}
        self.item_ratings: Dict[int, Dict[int, float]] = {}
        self.user_means: Dict[int, float] = {}
        self.global_mean: float = 0.0

        self._build_matrices()
        self._train_matrix_factorization()

    def _build_matrices(self) -> None:
        """Constructs utility matrices and calculates baseline averages."""
        total_rating_sum = 0.0
        total_count = len(self.ratings)

        for r in self.ratings:
            uid = r["user_id"]
            mid = r["movie_id"]
            val = float(r["rating"])

            self.user_ratings.setdefault(uid, {})[mid] = val
            self.item_ratings.setdefault(mid, {})[uid] = val
            total_rating_sum += val

        self.global_mean = total_rating_sum / total_count if total_count > 0 else 3.5

        for uid, r_dict in self.user_ratings.items():
            self.user_means[uid] = sum(r_dict.values()) / len(r_dict)

    # --------------------------------------------------------------------------
    # User-User Similarity & Pearson Correlation
    # --------------------------------------------------------------------------
    def calculate_user_similarity(self, user1: int, user2: int) -> float:
        """
        Computes Pearson Correlation Coefficient between two users.
        Returns value in [-1.0, 1.0].
        """
        if user1 not in self.user_ratings or user2 not in self.user_ratings:
            return 0.0

        r1 = self.user_ratings[user1]
        r2 = self.user_ratings[user2]
        common_items = set(r1.keys()).intersection(set(r2.keys()))

        if len(common_items) < 2:
            # Not enough co-rated items for statistical confidence
            return 0.0

        mean1 = self.user_means[user1]
        mean2 = self.user_means[user2]

        numerator = sum((r1[item] - mean1) * (r2[item] - mean2) for item in common_items)
        denom1 = math.sqrt(sum((r1[item] - mean1) ** 2 for item in common_items))
        denom2 = math.sqrt(sum((r2[item] - mean2) ** 2 for item in common_items))

        if denom1 == 0 or denom2 == 0:
            return 0.0

        return numerator / (denom1 * denom2)

    def predict_rating_user_based(self, user_id: int, movie_id: int, top_n_neighbors: int = 3) -> float:
        """
        Predicts rating using User-Based Collaborative Filtering:
        r_hat(u, i) = mean_u + sum(sim(u, v) * (r_v,i - mean_v)) / sum(|sim(u, v)|)
        """
        if user_id not in self.user_ratings:
            return self.global_mean

        if movie_id in self.user_ratings[user_id]:
            return self.user_ratings[user_id][movie_id]

        similarities: List[Tuple[int, float]] = []
        for other_user in self.user_ids:
            if other_user == user_id:
                continue
            if movie_id in self.user_ratings[other_user]:
                sim = self.calculate_user_similarity(user_id, other_user)
                if sim > 0:
                    similarities.append((other_user, sim))

        if not similarities:
            return self.user_means.get(user_id, self.global_mean)

        similarities.sort(key=lambda x: x[1], reverse=True)
        top_neighbors = similarities[:top_n_neighbors]

        num = 0.0
        denom = 0.0
        for neighbor_id, sim in top_neighbors:
            rating_diff = self.user_ratings[neighbor_id][movie_id] - self.user_means[neighbor_id]
            num += sim * rating_diff
            denom += abs(sim)

        if denom == 0:
            return self.user_means.get(user_id, self.global_mean)

        predicted = self.user_means[user_id] + (num / denom)
        return max(1.0, min(5.0, predicted))

    # --------------------------------------------------------------------------
    # Matrix Factorization (Funk-SVD with Regularized SGD)
    # --------------------------------------------------------------------------
    def _train_matrix_factorization(self) -> None:
        """
        Trains latent factor matrices P (User factors) and Q (Item factors)
        using Regularized Stochastic Gradient Descent.
        """
        num_users = len(self.user_ids)
        num_items = len(self.movie_ids)
        k = self.k_factors

        # Random initialization
        random.seed(42)
        self.P = [[random.uniform(0.1, 0.5) for _ in range(k)] for _ in range(num_users)]
        self.Q = [[random.uniform(0.1, 0.5) for _ in range(k)] for _ in range(num_items)]
        self.user_bias = [0.0] * num_users
        self.item_bias = [0.0] * num_items

        for epoch in range(self.epochs):
            for r in self.ratings:
                uid = r["user_id"]
                mid = r["movie_id"]
                rating = float(r["rating"])

                u_idx = self.user_to_idx[uid]
                i_idx = self.movie_to_idx[mid]

                # Prediction: r_hat = mu + b_u + b_i + dot(P[u], Q[i])
                dot = sum(self.P[u_idx][f] * self.Q[i_idx][f] for f in range(k))
                prediction = self.global_mean + self.user_bias[u_idx] + self.item_bias[i_idx] + dot
                error = rating - prediction

                # Update biases
                self.user_bias[u_idx] += self.lr * (error - self.reg * self.user_bias[u_idx])
                self.item_bias[i_idx] += self.lr * (error - self.reg * self.item_bias[i_idx])

                # Update latent factors
                for f in range(k):
                    p_val = self.P[u_idx][f]
                    q_val = self.Q[i_idx][f]
                    self.P[u_idx][f] += self.lr * (error * q_val - self.reg * p_val)
                    self.Q[i_idx][f] += self.lr * (error * p_val - self.reg * q_val)

    def predict_rating_svd(self, user_id: int, movie_id: int) -> float:
        """Predicts rating using trained SVD latent factors."""
        if user_id not in self.user_to_idx or movie_id not in self.movie_to_idx:
            return self.global_mean

        u_idx = self.user_to_idx[user_id]
        i_idx = self.movie_to_idx[movie_id]

        dot = sum(self.P[u_idx][f] * self.Q[i_idx][f] for f in range(self.k_factors))
        pred = self.global_mean + self.user_bias[u_idx] + self.item_bias[i_idx] + dot
        return max(1.0, min(5.0, pred))

    def recommend_for_user(self, user_id: int, top_k: int = 4, method: str = "svd") -> List[Dict[str, Any]]:
        """
        Recommends unrated movies for user_id based on predicted ratings.
        """
        rated_movie_ids = set(self.user_ratings.get(user_id, {}).keys())
        unrated_candidates = [m for m in self.movies if m["id"] not in rated_movie_ids]

        predictions: List[Tuple[int, float]] = []
        for movie in unrated_candidates:
            mid = movie["id"]
            if method == "svd":
                pred_rating = self.predict_rating_svd(user_id, mid)
            else:
                pred_rating = self.predict_rating_user_based(user_id, mid)
            predictions.append((mid, pred_rating))

        predictions.sort(key=lambda x: x[1], reverse=True)
        top_picks = predictions[:top_k]

        results = []
        for mid, pred_score in top_picks:
            m = self.movie_map[mid]
            results.append({
                "id": m["id"],
                "title": m["title"],
                "year": m["year"],
                "genres": m["genres"],
                "predicted_rating": round(pred_score, 2),
                "confidence_stars": "★" * int(round(pred_score)) + "☆" * (5 - int(round(pred_score)))
            })

        return results
