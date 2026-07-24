import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from ranking import build_metadata_matrix, recommend, DISCOVERY_PROFILES
from explainability import explain_recommendation, format_explanation

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"

st.set_page_config(page_title="Semantic Movie Discovery Engine", layout="wide")


# ---------------------------------------------------------------------------
# Chargement (mis en cache — ne s'exécute qu'une fois par session serveur)
# ---------------------------------------------------------------------------

@st.cache_resource
def load_data():
    df = pd.read_parquet(PROCESSED_DIR / "movies_preprocessed.parquet").reset_index(drop=True)
    embedding_matrix = np.load(PROCESSED_DIR / "embeddings.npy")
    metadata_matrix, _ = build_metadata_matrix(df)
    universe_path = PROCESSED_DIR / "movie_universe.parquet"
    universe_df = pd.read_parquet(universe_path) if universe_path.exists() else None
    return df, embedding_matrix, metadata_matrix, universe_df


@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


df, embedding_matrix, metadata_matrix, universe_df = load_data()
model = load_model()
quality_scores = df["quality_score"].values
popularity = df["popularity"].values


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

if "step" not in st.session_state:
    st.session_state.step = 1
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False
if "search_mode" not in st.session_state:
    st.session_state.search_mode = "Par vibe (texte libre)"
if "discovery_label" not in st.session_state:
    st.session_state.discovery_label = "Balanced"

profile_map = {"Safe": "safe", "Balanced": "balanced", "Hidden gems": "hidden_gems"}
profile = profile_map[st.session_state.discovery_label]
discovery_caption = {
    "Safe": "Recommandations consensuelles, proches du mainstream.",
    "Balanced": "Compromis pertinence / découverte.",
    "Hidden gems": "Favorise des films de qualité mais moins connus.",
}[st.session_state.discovery_label]


# ---------------------------------------------------------------------------
# Thème + CSS
# ---------------------------------------------------------------------------

LIGHT = dict(
    ink="#17151F", dim="#6B6875", faint="#9C98A8", border="#E4E1EC",
    page1="#FAF9FC", page2="#FFFFFF", surface="#FFFFFF",
    accent="#7C5CFC", accent_soft="#EFE9FE", accent_ink="#4A2FAE",
)
DARK = dict(
    ink="#F1EEFB", dim="#B4AFC7", faint="#7A7590", border="#332F44",
    page1="#141225", page2="#0E0C18", surface="#1C1930",
    accent="#9C7CFF", accent_soft="#2A2147", accent_ink="#C9B6FF",
)
theme = DARK if st.session_state.dark_mode else LIGHT

root_vars = f"""
:root {{
  --ink:{theme['ink']}; --dim:{theme['dim']}; --faint:{theme['faint']}; --border:{theme['border']};
  --accent:{theme['accent']}; --accent-soft:{theme['accent_soft']}; --accent-ink:{theme['accent_ink']};
  --page1:{theme['page1']}; --page2:{theme['page2']}; --surface:{theme['surface']};
  --r-lg:8px; --r-md:6px; --r-sm:4px;
}}
"""

STATIC_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

.stApp { background: var(--page2); color: var(--ink); font-family:'Inter',sans-serif; }
.block-container { max-width: 980px; padding-top: 1.5rem; }
h1,h2,h3,h4 { color: var(--ink); font-family:'Inter',sans-serif; }
[data-testid="stCaptionContainer"] { color: var(--faint) !important; }

/* nav */
.logo { font-weight:700; font-size:19px; letter-spacing:-0.01em; color:var(--ink); }
.logo span.brand { color:var(--accent); }
.logo-sub { font-size:12.5px; color:var(--dim); font-weight:400; margin-top:2px; }

/* badges / chips */
.step-badge { display:inline-flex; align-items:center; gap:8px; background:var(--accent-soft); color:var(--accent-ink);
  font-family:'IBM Plex Mono',monospace; font-size:11px; letter-spacing:0.06em; padding:0.3rem 0.65rem;
  border-radius: var(--r-sm); text-transform:uppercase; }
.progress { display:flex; gap:5px; margin: 0.8rem 0 1.6rem; }
.progress i { height:3px; width:32px; border-radius:2px; background:var(--border); display:inline-block; }
.progress i.on { background:var(--accent); }
.settings-chip { font-size:13px; color:var(--dim); margin-top:0.4rem; }

.block-label { font-family:'IBM Plex Mono',monospace; font-size:11px; letter-spacing:0.1em; text-transform:uppercase;
  color:var(--faint); margin: 1.4rem 0 0.6rem; }
.helper { font-size:12.5px; color:var(--faint); margin-top:0.5rem; font-style:italic; }
.page-title { font-size:1.9rem; font-weight:700; letter-spacing:-0.02em; margin: 0.4rem 0 1.2rem; }

/* buttons */
div[data-testid="stButton"] > button {
  border-radius: var(--r-md) !important; font-weight:600 !important; font-family:'Inter',sans-serif !important;
}
button[data-testid="baseButton-primary"] {
  background: var(--accent) !important; border: 1.5px solid var(--accent) !important; color:#fff !important;
}
button[data-testid="baseButton-secondary"] {
  background: transparent !important; border: 1.5px solid var(--border) !important; color: var(--ink) !important;
}

/* inputs */
div[data-testid="stTextInput"] input, div[data-baseweb="select"] > div {
  border-radius: var(--r-md) !important; border: 1.5px solid var(--border) !important;
  background: var(--surface) !important; color: var(--ink) !important;
}
div[data-testid="stTextInput"] input { font-style: italic; }

/* slider (discovery level) */
div[data-testid="stSlider"] [role="slider"] { background-color: var(--accent) !important; border-color: var(--accent) !important; }
div[data-testid="stSlider"] div[data-baseweb="slider"] > div > div { background: var(--accent) !important; }

/* preferences panel */
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--page1); border: 1px solid var(--border) !important; border-radius: var(--r-lg) !important;
  padding: 0.5rem 1rem;
}

/* recommendation cards */
.reco-card { border:1px solid var(--border); border-radius: var(--r-lg); overflow:hidden; background:var(--surface); margin-bottom:1.2rem; }
.poster { position:relative; aspect-ratio:16/9; }
.poster .decade-pill, .poster .score-pill {
  position:absolute; top:10px; font-family:'IBM Plex Mono',monospace; font-size:11px; padding:0.22rem 0.5rem; border-radius: var(--r-sm);
}
.poster .decade-pill { left:10px; background:rgba(255,255,255,0.88); color:#17151F; }
.poster .score-pill { right:10px; background:rgba(0,0,0,0.5); color:#fff; backdrop-filter:blur(3px); }
.poster.shape-ring::after { content:""; position:absolute; left:50%; top:36%; width:54px; height:54px;
  border:2px solid rgba(255,255,255,0.55); border-radius:50%; transform:translate(-50%,-50%); box-shadow:0 0 24px rgba(255,255,255,0.22); }
.poster.shape-horizon::before { content:""; position:absolute; left:0; right:0; bottom:30%; height:1px; background:rgba(255,255,255,0.4); }
.poster.shape-horizon::after { content:""; position:absolute; left:50%; bottom:16%; width:8px; height:22px;
  background:rgba(0,0,0,0.55); border-radius:3px 3px 0 0; transform:translateX(-50%); }
.poster.shape-swirl::after { content:""; position:absolute; inset:10px; border-radius:50%; border:1px solid rgba(255,255,255,0.28); }
.poster.shape-craters::before { content:""; position:absolute; inset:0;
  background-image:
    radial-gradient(9px 9px at 28% 34%, rgba(0,0,0,0.28), transparent),
    radial-gradient(13px 13px at 64% 55%, rgba(0,0,0,0.22), transparent),
    radial-gradient(7px 7px at 48% 72%, rgba(0,0,0,0.24), transparent); }

.card-body { padding: 1rem 1.1rem 1.15rem; }
.card-body h4 { font-size:1.05rem; font-weight:700; margin:0 0 0.45rem; }
.genres { display:flex; gap:0.35rem; margin-bottom:0.7rem; flex-wrap:wrap; }
.genres span { font-size:11px; color:var(--dim); border:1px solid var(--border); border-radius: var(--r-sm); padding:0.15rem 0.5rem; }
.detail-text { font-size:12.5px; color:var(--dim); line-height:1.5; margin:0 0 0.75rem; }
.score-row { display:flex; align-items:center; gap:10px; }
.score-row span { font-family:'IBM Plex Mono',monospace; font-size:11.5px; color:var(--faint); white-space:nowrap; }
.bar { flex:1; height:5px; background:var(--border); border-radius:3px; position:relative; }
.bar i { position:absolute; left:0; top:0; height:100%; border-radius:3px; background:var(--accent); }
.bar .dot { position:absolute; top:50%; width:10px; height:10px; background:var(--accent); border:2px solid var(--surface);
  border-radius:50%; transform:translate(-50%,-50%); }
"""

st.markdown(f"<style>{root_vars}{STATIC_CSS}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Nav bar
# ---------------------------------------------------------------------------

nav_l, nav_r = st.columns([6, 1])
with nav_l:
    st.markdown(
        '<div class="logo">Cine<span class="brand">Reco</span></div>'
        '<div class="logo-sub">Semantic Movie Discovery Engine</div>',
        unsafe_allow_html=True,
    )
with nav_r:
    st.toggle("Dark", key="dark_mode", label_visibility="visible")

st.markdown("<br>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# ÉTAPE 1 — Préférences
# ---------------------------------------------------------------------------

if st.session_state.step == 1:
    st.markdown(
        '<div class="step-badge">1 · Préférences</div>'
        '<div class="progress"><i class="on"></i><i></i></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<h1 class="page-title">Règle ta recherche</h1>', unsafe_allow_html=True)
    st.caption("Choisis comment CineReco doit chercher ton prochain film.")

    with st.container(border=True):
        st.markdown('<div class="block-label">Mode de recherche</div>', unsafe_allow_html=True)
        mc1, mc2 = st.columns(2)
        with mc1:
            if st.button(
                "✦  Par vibe",
                key="mode_vibe",
                type="primary" if st.session_state.search_mode.startswith("Par vibe") else "secondary",
                use_container_width=True,
            ):
                st.session_state.search_mode = "Par vibe (texte libre)"
                st.rerun()
            st.caption("Décris une ambiance, une émotion, un pitch — en texte libre.")
        with mc2:
            if st.button(
                "🎞  Par titre",
                key="mode_title",
                type="primary" if st.session_state.search_mode == "Par titre" else "secondary",
                use_container_width=True,
            ):
                st.session_state.search_mode = "Par titre"
                st.rerun()
            st.caption("Pars d'un film que tu as déjà aimé.")

        st.markdown('<div class="block-label">Discovery level</div>', unsafe_allow_html=True)
        st.select_slider("Discovery level", options=["Safe", "Balanced", "Hidden gems"],
                          key="discovery_label", label_visibility="collapsed")
        st.markdown(f'<div class="helper">{discovery_caption}</div>', unsafe_allow_html=True)

    st.write("")
    if st.button("Continuer vers la recherche →", type="primary", use_container_width=True):
        st.session_state.step = 2
        st.rerun()


# ---------------------------------------------------------------------------
# ÉTAPE 2 — Résultats
# ---------------------------------------------------------------------------

else:
    top_l, top_r = st.columns([4, 1])
    with top_l:
        st.markdown(
            '<div class="step-badge">2 · Résultats</div>'
            f'<div class="settings-chip">{st.session_state.search_mode} · {st.session_state.discovery_label} discovery</div>',
            unsafe_allow_html=True,
        )
    with top_r:
        if st.button("✎ Modifier", use_container_width=True):
            st.session_state.step = 1
            st.rerun()

    st.markdown('<h1 class="page-title">Trouve ton prochain film</h1>', unsafe_allow_html=True)

    query_idx = None
    query_row = None
    query_embedding_override = None

    if st.session_state.search_mode == "Par titre":
        title_choice = st.selectbox("Choisis un film", options=sorted(df["title"].tolist()))
        if title_choice:
            query_idx = int(df.index[df["title"] == title_choice][0])
            query_row = df.iloc[query_idx]
    else:
        vibe_text = st.text_input(
            "Décris l'ambiance que tu cherches",
            placeholder="un film contemplatif et mélancolique sur la solitude dans l'espace",
        )
        if vibe_text:
            query_embedding_override = model.encode([vibe_text])[0]

    def recommend_from_free_text(query_vector, k_final=10, top_k_candidates=200, profile="balanced", mmr_lambda=0.7):
        """Variante de ranking.recommend() pour une requête texte libre : on
        injecte un vecteur temporaire dans la matrice d'embeddings plutôt que
        de dupliquer toute la logique de scoring."""
        from ranking import generate_candidates, compute_hybrid_scores, mmr_rerank

        extended_matrix = np.vstack([embedding_matrix, query_vector.reshape(1, -1)])
        pseudo_query_idx = len(embedding_matrix)  # dernière ligne = notre requête

        candidate_idx, semantic_sims = generate_candidates(pseudo_query_idx, extended_matrix, top_k_candidates)
        sem = semantic_sims[candidate_idx]
        quality = quality_scores[candidate_idx]
        pop = popularity[candidate_idx]

        def _normalize(v):
            vmin, vmax = v.min(), v.max()
            return np.zeros_like(v) if vmax - vmin < 1e-9 else (v - vmin) / (vmax - vmin)

        weights = DISCOVERY_PROFILES[profile]
        score = (
            (weights["w_semantic"] + weights["w_metadata"]) * _normalize(sem)
            + weights["w_quality"] * _normalize(quality)
            - weights["popularity_penalty"] * _normalize(pop)
        )
        ranked = pd.DataFrame({
            "candidate_idx": candidate_idx, "semantic_sim": sem, "metadata_sim": np.zeros_like(sem),
            "quality_score": quality, "popularity": pop, "hybrid_score": score,
        }).sort_values("hybrid_score", ascending=False).reset_index(drop=True)

        return mmr_rerank(ranked, embedding_matrix, k=k_final, lambda_param=mmr_lambda)

    results = None
    if query_idx is not None:
        results = recommend(query_idx, embedding_matrix, metadata_matrix, quality_scores, popularity, profile=profile)
    elif query_embedding_override is not None:
        results = recommend_from_free_text(query_embedding_override, profile=profile)

    if results is not None:
        st.markdown(
            f'<div class="block-label" style="margin-top:1.8rem;">Recommandations · {len(results)} résultats</div>',
            unsafe_allow_html=True,
        )

        PALETTE = [
            ("#0B1830", "#060912"), ("#5B2313", "#170805"), ("#1D504B", "#082220"), ("#3B404B", "#101218"),
            ("#2A1B4A", "#120A24"), ("#3A2B12", "#150F06"), ("#122A3A", "#060F17"), ("#401B34", "#180A14"),
        ]
        SHAPES = ["shape-ring", "shape-horizon", "shape-swirl", "shape-craters"]

        def poster_style(title: str):
            h = int(hashlib.md5(title.encode("utf-8")).hexdigest(), 16)
            c1, c2 = PALETTE[h % len(PALETTE)]
            shape = SHAPES[(h // len(PALETTE)) % len(SHAPES)]
            return c1, c2, shape

        def render_card(title, decade, score, detail_html):
            c1, c2, shape = poster_style(str(title))
            pct = max(0.0, min(1.0, float(score))) * 100
            return f"""
            <div class="reco-card">
              <div class="poster {shape}" style="background:linear-gradient(180deg, {c1}, {c2});">
                <span class="decade-pill">{decade}</span>
                <span class="score-pill">score {score:.2f}</span>
              </div>
              <div class="card-body">
                <h4>{title}</h4>
                {detail_html}
                <div class="score-row">
                  <span>{score:.2f}</span>
                  <div class="bar"><i style="width:{pct:.0f}%"></i><div class="dot" style="left:{pct:.0f}%"></div></div>
                </div>
              </div>
            </div>
            """

        cols = st.columns(2)
        for i, (_, score_row) in enumerate(results.iterrows()):
            candidate_row = df.iloc[int(score_row["candidate_idx"])]
            with cols[i % 2]:
                if query_row is not None:
                    explanation = explain_recommendation(query_row, candidate_row, score_row)
                    detail_html = f'<p class="detail-text">{format_explanation(explanation)}</p>'
                else:
                    genres = candidate_row["genres"] if isinstance(candidate_row["genres"], list) else []
                    detail_html = '<div class="genres">' + "".join(f"<span>{g}</span>" for g in genres) + "</div>"
                st.markdown(
                    render_card(candidate_row["title"], candidate_row.get("decade", "?"),
                                float(score_row["hybrid_score"]), detail_html),
                    unsafe_allow_html=True,
                )


# ---------------------------------------------------------------------------
# Movie Universe
# ---------------------------------------------------------------------------

# st.divider()
# st.subheader("Movie Universe")
# st.caption("Projection UMAP du catalogue, clusters auto-labellisés (Module 9).")

# if universe_df is not None:
#     import plotly.express as px
#     fig = px.scatter(
#         universe_df, x="umap_x", y="umap_y", color="cluster_label",
#         hover_data=["title"], height=550,
#     )
#     fig.update_traces(marker=dict(size=5, opacity=0.7))
#     st.plotly_chart(fig, use_container_width=True)
# else:
#     st.info("Lance le notebook 07_movie_universe.ipynb pour générer cette visualisation.")
