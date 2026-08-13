"""
Task 4: Automated Unit Tests for Movie Recommendation System
CodSoft Artificial Intelligence Internship
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from dataset import MOVIES_METADATA, USER_RATINGS
from content_based import ContentBasedRecommender
from collaborative import CollaborativeFilteringRecommender
from hybrid_recommender import HybridRecommender
from evaluation import evaluate_collaborative_model, evaluate_ranking_precision


class TestRecommendationSystem(unittest.TestCase):

    def setUp(self):
        self.content_rec = ContentBasedRecommender(MOVIES_METADATA)
        self.collab_rec = CollaborativeFilteringRecommender(USER_RATINGS, MOVIES_METADATA)
        self.hybrid_rec = HybridRecommender(MOVIES_METADATA, USER_RATINGS, alpha=0.5)

    def test_tfidf_and_vocabulary_initialization(self):
        self.assertGreater(len(self.content_rec.vocabulary), 20)
        self.assertIn("inception", self.content_rec.title_map)
        self.assertIn(1, self.content_rec.doc_magnitudes)
        self.assertGreater(self.content_rec.doc_magnitudes[1], 0)

    def test_content_based_similarity_ranking(self):
        recs = self.content_rec.recommend("Inception", top_k=3)
        self.assertEqual(len(recs), 3)

        rec_titles = [r["title"] for r in recs]
        self.assertTrue("Interstellar" in rec_titles or "The Dark Knight" in rec_titles or "The Matrix" in rec_titles)
        self.assertGreater(recs[0]["similarity_score"], 0.1)

    def test_anime_recommendation_similarity(self):
        # Spirited Away should be closely matched with Your Name
        recs = self.content_rec.recommend("Spirited Away", top_k=2)
        self.assertEqual(recs[0]["title"], "Your Name")
        self.assertGreater(recs[0]["similarity_score"], 0.15)

    def test_user_similarity_pearson_correlation(self):
        sim_101_104 = self.collab_rec.calculate_user_similarity(101, 104)
        self.assertGreater(sim_101_104, 0.0)

    def test_svd_matrix_factorization_convergence(self):
        metrics = evaluate_collaborative_model()
        self.assertLess(metrics["SVD_RMSE"], 0.8)
        self.assertLess(metrics["SVD_MAE"], 0.6)

    def test_collaborative_user_recommendations(self):
        recs = self.collab_rec.recommend_for_user(103, top_k=3, method="svd")
        self.assertEqual(len(recs), 3)
        for r in recs:
            self.assertGreaterEqual(r["predicted_rating"], 1.0)
            self.assertLessEqual(r["predicted_rating"], 5.0)

    def test_hybrid_recommender_blending(self):
        recs = self.hybrid_rec.recommend(user_id=101, top_k=4)
        self.assertEqual(len(recs), 4)
        for r in recs:
            self.assertIn("hybrid_match", r)
            self.assertIn("content_score", r)
            self.assertIn("collab_score", r)

    def test_cold_start_handling(self):
        recs = self.hybrid_rec.recommend(user_id=999, top_k=4)
        self.assertEqual(len(recs), 4)
        self.assertGreater(recs[0]["hybrid_match"], 0)

    def test_ranking_precision_metrics(self):
        metrics = evaluate_ranking_precision(k=3)
        self.assertGreater(metrics["Precision@3"], 0.0)
        self.assertEqual(metrics["HitRate@3"], 1.0)


if __name__ == "__main__":
    unittest.main()
