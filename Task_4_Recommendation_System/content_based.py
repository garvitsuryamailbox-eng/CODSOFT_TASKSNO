"""
Task 4: Content-Based Filtering Movie Recommender
CodSoft Artificial Intelligence Internship

Features:
- Metadata Soup Generation (Genres, Director, Top Cast, Plot Overview)
- Custom TF-IDF (Term Frequency - Inverse Document Frequency) Vectorizer
- Cosine Similarity Matrix Computation
- Query-Based & Item-to-Item Similarity Recommender
"""

import math
import re
from typing import List, Dict, Any, Tuple, Optional
from dataset import MOVIES_METADATA


class ContentBasedRecommender:
    """
    Recommends movies using TF-IDF representation and Cosine Similarity.
    """

    STOP_WORDS = {
        "a", "an", "the", "in", "on", "at", "of", "for", "to", "from", "by", "with",
        "and", "or", "is", "are", "was", "were", "it", "this", "that", "his", "her",
        "their", "as", "who", "whom", "which", "into", "through", "when", "where", "after"
    }

    def __init__(self, movies: Optional[List[Dict[str, Any]]] = None):
        self.movies = movies if movies is not None else MOVIES_METADATA
        self.movie_map = {m["id"]: m for m in self.movies}
        self.title_map = {m["title"].lower(): m["id"] for m in self.movies}

        # Build vocabulary, TF-IDF vectors, and similarity matrix
        self.vocabulary: List[str] = []
        self.vocab_index: Dict[str, int] = {}
        self.idf_weights: Dict[str, float] = {}
        self.tfidf_matrix: Dict[int, Dict[int, float]] = {}  # movie_id -> {feature_idx: tfidf_val}
        self.doc_magnitudes: Dict[int, float] = {}
        self.similarity_matrix: Dict[Tuple[int, int], float] = {}

        self._fit_transform()

    def _tokenize(self, text: str) -> List[str]:
        """Cleans and extracts lowercased alphabetic tokens without stop words."""
        cleaned = re.sub(r"[^\w\s]", " ", text.lower())
        tokens = [w for w in cleaned.split() if len(w) > 2 and w not in self.STOP_WORDS]
        return tokens

    def _create_metadata_soup(self, movie: Dict[str, Any]) -> str:
        """
        Combines genres (repeated for weighting), director, cast, and overview.
        """
        genres_str = " ".join(movie.get("genres", []))
        # Weight genres and director 2x
        weighted_genres = f"{genres_str} {genres_str}"
        director = movie.get("director", "")
        weighted_director = f"{director} {director}"
        cast_str = " ".join(movie.get("cast", []))
        overview = movie.get("overview", "")

        return f"{weighted_genres} {weighted_director} {cast_str} {overview}"

    def _fit_transform(self) -> None:
        """Computes TF-IDF vectors and pairwise Cosine Similarities."""
        doc_tokens: Dict[int, List[str]] = {}
        doc_freqs: Dict[str, int] = {}
        total_docs = len(self.movies)

        # 1. Tokenize each movie's metadata soup
        for movie in self.movies:
            m_id = movie["id"]
            soup = self._create_metadata_soup(movie)
            tokens = self._tokenize(soup)
            doc_tokens[m_id] = tokens

            unique_tokens = set(tokens)
            for token in unique_tokens:
                doc_freqs[token] = doc_freqs.get(token, 0) + 1

        # 2. Build vocabulary and IDF
        self.vocabulary = sorted(list(doc_freqs.keys()))
        self.vocab_index = {w: i for i, w in enumerate(self.vocabulary)}

        for token, df in doc_freqs.items():
            # Smooth IDF: ln((1 + N) / (1 + df)) + 1
            self.idf_weights[token] = math.log((1 + total_docs) / (1 + df)) + 1.0

        # 3. Compute TF-IDF vectors & Euclidean magnitudes
        for m_id, tokens in doc_tokens.items():
            token_count = len(tokens)
            if token_count == 0:
                continue

            tf_counts: Dict[str, int] = {}
            for t in tokens:
                tf_counts[t] = tf_counts.get(t, 0) + 1

            vec: Dict[int, float] = {}
            sum_sq = 0.0
            for t, count in tf_counts.items():
                if t in self.vocab_index:
                    idx = self.vocab_index[t]
                    tf = count / token_count
                    idf = self.idf_weights[t]
                    val = tf * idf
                    vec[idx] = val
                    sum_sq += val * val

            self.tfidf_matrix[m_id] = vec
            self.doc_magnitudes[m_id] = math.sqrt(sum_sq) if sum_sq > 0 else 1.0

        # 4. Compute Pairwise Cosine Similarity Matrix
        for m1 in self.movies:
            id1 = m1["id"]
            vec1 = self.tfidf_matrix.get(id1, {})
            mag1 = self.doc_magnitudes.get(id1, 1.0)

            for m2 in self.movies:
                id2 = m2["id"]
                if (id2, id1) in self.similarity_matrix:
                    self.similarity_matrix[(id1, id2)] = self.similarity_matrix[(id2, id1)]
                    continue

                if id1 == id2:
                    self.similarity_matrix[(id1, id2)] = 1.0
                    continue

                vec2 = self.tfidf_matrix.get(id2, {})
                mag2 = self.doc_magnitudes.get(id2, 1.0)

                # Dot product of sparse vectors
                dot = 0.0
                for idx, val in vec1.items():
                    if idx in vec2:
                        dot += val * vec2[idx]

                sim = dot / (mag1 * mag2) if (mag1 * mag2) > 0 else 0.0
                self.similarity_matrix[(id1, id2)] = sim

    def get_similarity(self, movie_id_1: int, movie_id_2: int) -> float:
        """Returns cosine similarity between two movie IDs [0.0 - 1.0]."""
        return self.similarity_matrix.get((movie_id_1, movie_id_2), 0.0)

    def recommend(self, title_or_id: Any, top_k: int = 4) -> List[Dict[str, Any]]:
        """
        Recommends top_k movies most similar to the given title or movie_id.
        """
        target_id: Optional[int] = None
        if isinstance(title_or_id, int):
            target_id = title_or_id
        elif isinstance(title_or_id, str):
            target_id = self.title_map.get(title_or_id.lower())

        if target_id is None or target_id not in self.movie_map:
            # Fallback search by partial title match
            for t_lower, mid in self.title_map.items():
                if isinstance(title_or_id, str) and title_or_id.lower() in t_lower:
                    target_id = mid
                    break

        if target_id is None:
            return []

        target_movie = self.movie_map[target_id]
        scores: List[Tuple[int, float]] = []

        for movie in self.movies:
            mid = movie["id"]
            if mid == target_id:
                continue
            sim = self.get_similarity(target_id, mid)
            scores.append((mid, sim))

        # Sort descending by similarity
        scores.sort(key=lambda x: x[1], reverse=True)
        top_results = scores[:top_k]

        recommendations = []
        for mid, sim in top_results:
            m = self.movie_map[mid]
            # Common overlapping genres
            common_genres = list(set(target_movie["genres"]).intersection(set(m["genres"])))
            recommendations.append({
                "id": m["id"],
                "title": m["title"],
                "year": m["year"],
                "genres": m["genres"],
                "director": m["director"],
                "similarity_score": round(sim, 4),
                "match_percentage": f"{round(sim * 100, 1)}%",
                "common_genres": common_genres,
                "same_director": target_movie["director"] == m["director"]
            })

        return recommendations
