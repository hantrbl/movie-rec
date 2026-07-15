"""
Explainability.

Breaks the hybrid score down into its components, and extracts "human"
signals (shared genres, common director, shared keywords) to turn an
opaque score into a readable explanation.
"""

import pandas as pd
import numpy as np

def explain_recommendation(query_row: pd.Series, candidate_row: pd.Series, score_row: pd.Series) -> dict:
    query_genres = set(query_row["genres"]) if isinstance(query_row["genres"], (list, tuple, np.ndarray)) else set()
    cand_genres = set(candidate_row["genres"]) if isinstance(candidate_row["genres"], (list, tuple, np.ndarray)) else set()
    shared_genres = sorted(query_genres & cand_genres)

    query_keywords = set(query_row["keywords"]) if isinstance(query_row["keywords"], (list, tuple, np.ndarray)) else set()
    cand_keywords = set(candidate_row["keywords"]) if isinstance(candidate_row["keywords"], (list, tuple, np.ndarray)) else set()
    shared_keywords = sorted(query_keywords & cand_keywords)

    same_director = (
        query_row.get("director") is not None
        and query_row.get("director") == candidate_row.get("director")
    )

    return {
        "title": candidate_row["title"],
        "hybrid_score": round(float(score_row["hybrid_score"]), 3),
        "contributions": {
            "semantic_similarity": round(float(score_row["semantic_sim"]), 3),
            "metadata_similarity": round(float(score_row["metadata_sim"]), 3),
            "quality_score": round(float(score_row["quality_score"]), 3),
        },
        "shared_genres": shared_genres,
        "shared_keywords": shared_keywords[:5],
        "same_director": candidate_row.get("director") if same_director else None,
    }


def format_explanation(explanation: dict, rank: int | None = None) -> str:
    header = f"#{rank}  " if rank else ""
    header += f"{explanation['title']}  (score: {explanation['hybrid_score']})"

    reasons = []
    sem = explanation["contributions"]["semantic_similarity"]
    if sem >= 0.7:
        reasons.append(f"Very similar story & themes (semantic: {sem})")
    elif sem >= 0.5:
        reasons.append(f"Semantic similarity ({sem})")

    if explanation["shared_genres"]:
        reasons.append(f"Shared genres: {', '.join(explanation['shared_genres'])}")
    if explanation["shared_keywords"]:
        reasons.append(f"Shared themes: {', '.join(explanation['shared_keywords'][:3])}")
    if explanation["same_director"]:
        reasons.append(f"Same director: {explanation['same_director']}")
    if explanation["contributions"]["quality_score"] > 8:
        reasons.append("High-quality movie")

    if not reasons:
        reasons.append("Overall semantic closeness of the synopsis")

    body = "\n".join(f"    • {r}" for r in reasons)
    return f"{header}\n{body}"
