"""
Explainability.

Breaks the hybrid score down into its components, and extracts "human"
signals (shared genres, common director, shared keywords) to turn an
opaque score into a readable explanation.
"""

import pandas as pd


def explain_recommendation(query_row: pd.Series, candidate_row: pd.Series, score_row: pd.Series) -> dict:
    query_genres = set(query_row["genres"]) if isinstance(query_row["genres"], list) else set()
    cand_genres = set(candidate_row["genres"]) if isinstance(candidate_row["genres"], list) else set()
    shared_genres = sorted(query_genres & cand_genres)

    query_keywords = set(query_row["keywords"]) if isinstance(query_row["keywords"], list) else set()
    cand_keywords = set(candidate_row["keywords"]) if isinstance(candidate_row["keywords"], list) else set()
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


def format_explanation(explanation: dict) -> str:
    """Converts the explanation dict into a readable sentence for the Streamlit UI."""
    parts = []
    if explanation["shared_genres"]:
        parts.append(f"shared genre ({', '.join(explanation['shared_genres'])})")
    if explanation["same_director"]:
        parts.append(f"same director ({explanation['same_director']})")
    if explanation["shared_keywords"]:
        parts.append(f"shared keywords ({', '.join(explanation['shared_keywords'])})")

    reason = ", ".join(parts) if parts else "semantic similarity of the synopsis"
    return f"{explanation['title']} -> recommended for : {reason} (score {explanation['hybrid_score']})"
