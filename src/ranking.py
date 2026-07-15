"""
Modules 4-5-6 — candidate generation, hybrid ranking, MMR diversification.

One file since these are stages of the same pipeline (see recommend() at
the bottom) -- but each function still works standalone / is testable on
its own.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def build_metadata_soup(row) -> str:
    """Genres/keywords/director -> single-token tags (spaces -> _), so
    CountVectorizer treats "science fiction" as one tag, not two words."""
    genres = row["genres"] if isinstance(row["genres"], list) else []
    keywords = row["keywords"] if isinstance(row["keywords"], list) else []
    director = [row["director"]] if row.get("director") else []
    tags = [t.replace(" ", "_").lower() for t in (genres + keywords + director)]
    return " ".join(tags)


def build_metadata_matrix(df: pd.DataFrame):
    """Multi-hot vectors for genres+keywords+director. Binary, not TF-IDF --
    these are categorical tags, not free text, so presence/absence is what
    matters, not frequency."""
    soup = df.apply(build_metadata_soup, axis=1)
    vectorizer = CountVectorizer(binary=True)
    matrix = vectorizer.fit_transform(soup)
    return matrix, vectorizer


# Module 4 — candidate generation (top-200 by semantic similarity)

def generate_candidates(query_idx: int, embedding_matrix: np.ndarray, top_k: int = 200):
    """Top_k closest films semantically (excluding the query itself),
    sorted closest-first. argpartition so we don't sort the whole
    catalogue when we only need the top_k."""
    query_vec = embedding_matrix[query_idx].reshape(1, -1)
    sims = cosine_similarity(query_vec, embedding_matrix)[0]
    sims[query_idx] = -np.inf

    k = min(top_k, len(sims) - 1)
    candidate_idx = np.argpartition(-sims, k)[:k]
    candidate_idx = candidate_idx[np.argsort(-sims[candidate_idx])]
    return candidate_idx, sims


# Module 5 — hybrid ranking: 70% semantic + 20% metadata + 10% quality

DISCOVERY_PROFILES = {
    "safe":        {"w_semantic": 0.75, "w_metadata": 0.15, "w_quality": 0.10, "popularity_penalty": 0.0},
    "balanced":    {"w_semantic": 0.70, "w_metadata": 0.20, "w_quality": 0.10, "popularity_penalty": 0.0},
    "hidden_gems": {"w_semantic": 0.70, "w_metadata": 0.20, "w_quality": 0.10, "popularity_penalty": 0.35},
}


def _normalize(values: np.ndarray) -> np.ndarray:
    """Min-max to [0,1] -- needed before summing signals on different
    scales (cosine sim [0,1] vs quality [0,10])."""
    vmin, vmax = values.min(), values.max()
    if vmax - vmin < 1e-9:
        return np.zeros_like(values)
    return (values - vmin) / (vmax - vmin)


def compute_hybrid_scores(
    candidate_idx: np.ndarray,
    semantic_sims: np.ndarray,
    metadata_matrix,
    query_idx: int,
    quality_scores: np.ndarray,
    popularity: np.ndarray,
    profile: str = "balanced",
) -> pd.DataFrame:
    """Hybrid score per candidate. hidden_gems' popularity_penalty never
    touches the semantic score itself -- subtracted AFTER normalization,
    so it only reorders the final list, doesn't change base relevance."""
    weights = DISCOVERY_PROFILES[profile]

    sem = semantic_sims[candidate_idx]
    meta = cosine_similarity(metadata_matrix[query_idx], metadata_matrix[candidate_idx]).flatten()
    quality = quality_scores[candidate_idx]
    pop = popularity[candidate_idx]

    score = (
        weights["w_semantic"] * _normalize(sem)
        + weights["w_metadata"] * _normalize(meta)
        + weights["w_quality"] * _normalize(quality)
        - weights["popularity_penalty"] * _normalize(pop)
    )

    return pd.DataFrame({
        "candidate_idx": candidate_idx,
        "semantic_sim": sem,
        "metadata_sim": meta,
        "quality_score": quality,
        "popularity": pop,
        "hybrid_score": score,
    }).sort_values("hybrid_score", ascending=False).reset_index(drop=True)


# Module 6 — MMR diversification

def mmr_rerank(
    ranked_df: pd.DataFrame,
    embedding_matrix: np.ndarray,
    k: int = 10,
    lambda_param: float = 0.7,
) -> pd.DataFrame:
    """Each round picks the candidate maximizing
        lambda * relevance - (1 - lambda) * max_sim_to_already_selected
    so the final list doesn't end up full of near-duplicates."""
    remaining = ranked_df.copy().reset_index(drop=True)
    remaining["relevance"] = _normalize(remaining["hybrid_score"].values)

    selected_rows, selected_embeddings = [], []

    while len(selected_rows) < k and len(remaining) > 0:
        if not selected_embeddings:
            mmr_scores = remaining["relevance"].values
        else:
            cand_embeddings = embedding_matrix[remaining["candidate_idx"].values]
            sim_to_selected = cosine_similarity(cand_embeddings, np.vstack(selected_embeddings))
            redundancy = sim_to_selected.max(axis=1)
            mmr_scores = lambda_param * remaining["relevance"].values - (1 - lambda_param) * redundancy

        best_pos = int(np.argmax(mmr_scores))
        best_row = remaining.iloc[best_pos]
        selected_rows.append(best_row)
        selected_embeddings.append(embedding_matrix[int(best_row["candidate_idx"])])
        remaining = remaining.drop(remaining.index[best_pos]).reset_index(drop=True)

    result = pd.DataFrame(selected_rows).reset_index(drop=True)
    # pd.DataFrame(list_of_Series) upcasts the whole row to one dtype ->
    # candidate_idx silently becomes float64. Cast back or embedding_matrix[...]
    # indexing blows up with an IndexError.
    result["candidate_idx"] = result["candidate_idx"].astype(int)
    return result


# Single entry point: query -> final recommendations

def recommend(
    query_idx: int,
    embedding_matrix: np.ndarray,
    metadata_matrix,
    quality_scores: np.ndarray,
    popularity: np.ndarray,
    top_k_candidates: int = 200,
    k_final: int = 10,
    profile: str = "balanced",
    mmr_lambda: float = 0.7,
) -> pd.DataFrame:
    candidate_idx, semantic_sims = generate_candidates(query_idx, embedding_matrix, top_k_candidates)
    ranked = compute_hybrid_scores(
        candidate_idx, semantic_sims, metadata_matrix, query_idx, quality_scores, popularity, profile
    )
    return mmr_rerank(ranked, embedding_matrix, k=k_final, lambda_param=mmr_lambda)