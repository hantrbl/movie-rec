"""
Scoring functions reused throughout the pipeline.

`weighted_rating()` to construct a reliable quality score
(independent of popularity).
"""

def weighted_rating(
    vote_average: float | None,
    vote_count: int | None,
    mean_vote_average: float,
    min_votes: int,
) -> float | None:
    """
    Bayesian weighted rating — the same formula IMDb uses for its Top 250:
        WR = (v / (v + m)) * R + (m / (v + m)) * C
    R = the movie’s average rating
    v = the movie’s number of votes
    m = the minimum number of votes required for a rating to be considered reliable
    C = the average rating across the entire catalog
    This prevents a movie with a rating of 8.8/10 based on 15 votes from outranking a movie with a rating of 8.2/10
    based on 120,000 votes.
    """
    if vote_count is None or vote_average is None:
        return None
    v = vote_count
    R = vote_average
    m = min_votes
    C = mean_vote_average
    return (v / (v + m)) * R + (m / (v + m)) * C

# ---------------------------------------------------------------------------
# Beyond-accuracy metrics
# ---------------------------------------------------------------------------
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def intra_list_diversity(embedding_matrix: np.ndarray, indices) -> float:
    """Computes the average pairwise dissimilarity (1 − cosine similarity)
    between all recommended movies. Higher values indicate a more diverse
    recommendation list. """
    indices = list(indices)
    if len(indices) < 2:
        return 0.0
    vectors = embedding_matrix[indices]
    sims = cosine_similarity(vectors)
    n = len(indices)
    return 1 - ((sims.sum() - n) / (n * (n - 1)))


def novelty(popularity_values, max_popularity: float) -> float:
    """Measures the average novelty of a recommendation list using movie
    popularity as a proxy. Less popular movies receive higher novelty
    scores, encouraging recommendations beyond the most obvious titles."""
    scores = [-np.log2(max(p, 1e-9) / max_popularity) for p in popularity_values]
    return float(np.mean(scores))


def catalog_coverage(all_recommended_indices, catalog_size: int) -> float:
    """Measures the proportion of the catalog that appears at least once
    across a set of recommendation queries. Higher coverage indicates that
    the recommender makes use of a larger portion of the catalog instead of
    repeatedly recommending the same movies."""
    return len(set(all_recommended_indices)) / catalog_size


def serendipity_proxy(recommended_indices, baseline_indices, quality_scores, quality_threshold: float) -> float:
    """Approximates serendipity by measuring the proportion of recommended
    movies that are absent from a simple baseline (e.g., most popular movies
    of the same genre) while still exceeding a minimum quality threshold.
    This avoids rewarding recommendations that are merely obscure but poor."""
    baseline_set = set(baseline_indices)
    count = 0
    for idx in recommended_indices:
        if idx not in baseline_set and quality_scores[idx] >= quality_threshold:
            count += 1
    return count / len(recommended_indices) if len(recommended_indices) else 0.0


def popularity_bias(recommended_popularity, catalog_mean_popularity: float) -> float:
    """Ratio average popularity of recs / average popularity of the entire catalog.
    Values:
    - > 1 : recommendations are biased toward popular movies.
    - = 1 : recommendations reflect the catalog average.
    - < 1 : recommendations favor less popular movies."""
    return float(np.mean(recommended_popularity)) / catalog_mean_popularity
