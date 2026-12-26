"""Recommender core for the Steam Recommender desktop application.

Pure numpy + pandas implementation of the scoring pipeline exported by
Notebook 3. It mirrors the Streamlit reference app (``app/app.py``) without
requiring scikit-learn, scipy, lightgbm or pyarrow at runtime:

* the two base feature matrices are stored as compressed CSR ``.npz`` files
  and queried with a numpy sparse dot product (exact cosine similarity for
  L2-normalised matrices);
* the reranker quality signals are read from the pre-computed
  ``supervised_quality_pred`` / ``mlp_quality_pred`` columns of the slim
  application table;
* the application table is loaded from ``games_app_table.pkl.gz`` (bundled
  with the .exe) or ``games_app_table.parquet`` (development checkout).
"""

from __future__ import annotations

import gzip
import json
import math
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd


EDITION_WORD_PATTERN = re.compile(
    r"\b("
    r"complete|definitive|remastered|remaster|enhanced|ultimate|deluxe|gold|goty|"
    r"game of the year|collector'?s|anniversary|special|standard|premium|edition|"
    r"demo|trial|soundtrack|ost|bundle|pack|dlc"
    r")\b",
    flags=re.IGNORECASE,
)
PUNCT_PATTERN = re.compile(r"[^a-z0-9ivxlcdm]+", flags=re.IGNORECASE)

MODEL_DISPLAY_NAMES = {
    "07_hybrid_content": "Hybrid — Content",
    "08_hybrid_balanced": "Hybrid — Balanced",
    "09_hybrid_quality": "Hybrid — Quality",
    "10_supervised_reranker": "Supervised LightGBM",
    "11_mlp_reranker": "MLP Neural Reranker",
}


def normalize_name_tokens(value: Any) -> frozenset[str]:
    if not isinstance(value, str) or not value:
        return frozenset()
    cleaned = re.sub(r"[^a-z0-9]+", " ", value.lower())
    return frozenset(tok for tok in cleaned.split() if tok)


def name_family_tokens(value: Any) -> frozenset[str]:
    if not isinstance(value, str) or not value:
        return frozenset()
    text = PUNCT_PATTERN.sub(" ", value.lower())
    text = EDITION_WORD_PATTERN.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        text = re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()
    return frozenset(text.split())


def parse_list_cell(cell: Any) -> list[str]:
    if cell is None:
        return []
    if isinstance(cell, float) and math.isnan(cell):
        return []
    text = str(cell).strip()
    if not text:
        return []
    return [token.strip() for token in text.split(",") if token.strip()]


def clamp_unit(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def minmax_array(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros_like(arr, dtype=np.float64)
    lo = arr[finite].min()
    hi = arr[finite].max()
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float64)
    out = (arr - lo) / (hi - lo)
    out[~finite] = 0.0
    return out


def token_jaccard(tokens_a: frozenset[str], tokens_b: frozenset[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


class SparseMatrix:
    """CSR matrix stored as plain numpy arrays (no scipy dependency)."""

    def __init__(self, data: Any, indices: Any, indptr: Any, shape: Any) -> None:
        self.data = np.asarray(data, dtype=np.float32)
        self.indices = np.asarray(indices, dtype=np.int32)
        self.indptr = np.asarray(indptr, dtype=np.int64)
        self.shape = tuple(int(x) for x in shape)
        row_nnz = np.diff(self.indptr)
        self._nonempty = row_nnz > 0
        self._starts = self.indptr[:-1][self._nonempty]

    @classmethod
    def load_npz(cls, path: Path) -> "SparseMatrix":
        with np.load(path) as payload:
            return cls(payload["data"], payload["indices"], payload["indptr"], payload["shape"])

    @property
    def n_rows(self) -> int:
        return self.shape[0]

    def row(self, row_id: int) -> tuple[np.ndarray, np.ndarray]:
        start, end = int(self.indptr[row_id]), int(self.indptr[row_id + 1])
        return self.indices[start:end], self.data[start:end]

    def dot_sparse(self, q_indices: np.ndarray, q_data: np.ndarray) -> np.ndarray:
        q_dense = np.zeros(self.shape[1], dtype=np.float32)
        q_dense[q_indices] = q_data
        return self.dot_dense(q_dense)

    def dot_dense(self, q_dense: np.ndarray) -> np.ndarray:
        q_dense = np.asarray(q_dense, dtype=np.float32)
        prod = self.data * q_dense[self.indices]
        scores = np.zeros(self.shape[0], dtype=np.float32)
        if len(self._starts):
            scores[self._nonempty] = np.add.reduceat(prod, self._starts)
        return scores


@dataclass
class ModelConfig:
    model_name: str
    display_name: str
    is_reranker: bool
    quality_col: str
    weights: dict[str, float]
    base_models: dict[str, str]


@dataclass
class Candidate:
    appid: int
    content_sim: float = 0.0
    structured_sim: float = 0.0
    quality_signal: float = 0.0
    review_confidence: float = 0.0
    name_similarity: float = 0.0
    score: float = 0.0


@dataclass
class Filters:
    genres: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    platforms: list[str] = field(default_factory=list)
    year_range: Optional[tuple[int, int]] = None
    free_only: bool = False
    max_price: Optional[float] = None
    min_reviews: int = 0
    min_bayes: float = 0.0

    def any_active(self) -> bool:
        return any(
            [
                self.genres,
                self.tags,
                self.platforms,
                self.year_range is not None,
                self.free_only,
                self.max_price is not None,
                self.min_reviews > 0,
                self.min_bayes > 0.0,
            ]
        )


@dataclass
class Recommendation:
    appid: int
    name: str
    header_image: str
    genres: list[str]
    tags: list[str]
    price: float
    bayes_rating: float
    total_reviews: int
    release_year: int
    score: float
    content_sim: float
    structured_sim: float
    quality_signal: float
    shared_genres: list[str]
    shared_tags: list[str]
    name_similarity: float


@dataclass
class GameSummary:
    appid: int
    name: str
    header_image: str
    screenshots: list[str]
    genres: list[str]
    tags: list[str]
    price: float
    bayes_rating: float
    total_reviews: int
    release_year: int
    description: str
    windows: bool
    mac: bool
    linux: bool


def default_artifacts_dir() -> Path:
    import sys

    if getattr(sys, "frozen", False):
        base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
        return base / "artifacts"
    return Path(__file__).resolve().parent.parent


def load_games_table(artifacts_dir: Path) -> pd.DataFrame:
    pkl_path = artifacts_dir / "games_app_table.pkl.gz"
    if pkl_path.exists():
        with gzip.open(pkl_path, "rb") as handle:
            return pickle.load(handle)
    parquet_path = artifacts_dir / "games_app_table.parquet"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    raise FileNotFoundError(
        f"games_app_table.pkl.gz / games_app_table.parquet not found in {artifacts_dir}"
    )


class RecommenderCore:
    def __init__(self, artifacts_dir: Optional[Path] = None) -> None:
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir else default_artifacts_dir()
        self.meta = json.loads((self.artifacts_dir / "model_metadata.json").read_text(encoding="utf-8"))
        self.games = load_games_table(self.artifacts_dir).reset_index(drop=True)

        self.appid_col = self.games["AppID"].astype(np.int64).to_numpy()
        self.appid_to_row = {int(appid): idx for idx, appid in enumerate(self.appid_col)}
        self.name_col = self.games["Name"].astype(str).tolist()
        self.header_col = self.games["Header image"].astype(str).tolist()
        self.screenshots_col = self.games["Screenshots"].astype(str).tolist()
        self.genres_col = self.games["Genres"].astype(str).tolist()
        self.tags_col = self.games["Tags"].astype(str).tolist()
        self.description_col = self.games["description_text"].astype(str).tolist()
        self.price_col = pd.to_numeric(self.games["Price"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        self.bayes_col = pd.to_numeric(self.games["bayes_rating"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        self.reviews_col = pd.to_numeric(self.games["total_reviews"], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
        self.year_col = pd.to_numeric(self.games["release_year"], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
        self.review_conf_col = pd.to_numeric(self.games["review_confidence"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        self.windows_col = self.games["Windows"].fillna(False).astype(bool).to_numpy()
        self.mac_col = self.games["Mac"].fillna(False).astype(bool).to_numpy()
        self.linux_col = self.games["Linux"].fillna(False).astype(bool).to_numpy()

        self.genre_lists = [parse_list_cell(value) for value in self.genres_col]
        self.tag_lists = [parse_list_cell(value) for value in self.tags_col]
        self.genre_sets = [frozenset(item.lower() for item in items) for items in self.genre_lists]
        self.tag_sets = [frozenset(item.lower() for item in items) for items in self.tag_lists]
        self.name_tokens = [normalize_name_tokens(value) for value in self.name_col]
        self.name_family = [name_family_tokens(value) for value in self.name_col]

        self.quality_columns: dict[str, np.ndarray] = {}
        for column in ("bayes_rating", "supervised_quality_pred", "mlp_quality_pred"):
            if column == "bayes_rating":
                self.quality_columns[column] = self.bayes_col
            elif column in self.games.columns:
                values = pd.to_numeric(self.games[column], errors="coerce").to_numpy(dtype=np.float64)
                values = np.where(np.isfinite(values), values, self.bayes_col)
                self.quality_columns[column] = values

        self.content_matrix = SparseMatrix.load_npz(
            self.artifacts_dir / f"{self.meta['best_content_model']}_feature_matrix.npz"
        )
        self.structured_matrix = SparseMatrix.load_npz(
            self.artifacts_dir / f"{self.meta['structured_model']}_feature_matrix.npz"
        )

        self.top_k = int(self.meta.get("top_k", 20))
        self.candidate_k = int(self.meta.get("candidate_k", 250))
        self.hybrid_candidate_k = int(self.meta.get("hybrid_candidate_k", 100))
        self.user_rating_neutral = float(self.meta.get("user_rating_neutral", 5.5))
        self.user_rating_min, self.user_rating_max = self.meta.get("user_rating_scale", [1.0, 10.0])
        self.quality_threshold = float(self.meta["quality_guardrail"]["bayes_rating_threshold"])
        self.min_guardrail_reviews = int(self.meta["quality_guardrail"]["min_reviews"])
        self.selected_model = str(self.meta.get("selected_model", "09_hybrid_quality"))
        self.selectable_models = list(self.meta.get("selectable_models", []))
        self.models = self._build_models()

        self.leaderboard = self._read_csv("model_leaderboard.csv")
        self.selectable_leaderboard = self._read_csv("selectable_model_leaderboard.csv")
        self.filter_options = self._build_filter_options()

    def _read_csv(self, name: str) -> pd.DataFrame:
        path = self.artifacts_dir / name
        if not path.exists():
            return pd.DataFrame()
        return pd.read_csv(path)

    def _build_models(self) -> dict[str, ModelConfig]:
        models: dict[str, ModelConfig] = {}
        hybrid_configs = self.meta.get("hybrid_configs", {})
        for model_name in self.selectable_models:
            config = hybrid_configs.get(model_name, {})
            weights = {key: float(value) for key, value in config.get("weights", {}).items()}
            base_models = dict(config.get("base_models", {}))
            is_reranker = model_name in ("10_supervised_reranker", "11_mlp_reranker")
            models[model_name] = ModelConfig(
                model_name=model_name,
                display_name=MODEL_DISPLAY_NAMES.get(model_name, model_name),
                is_reranker=is_reranker,
                quality_col=str(config.get("quality_col", "bayes_rating")),
                weights=weights,
                base_models=base_models,
            )
        return models

    def _build_filter_options(self) -> dict[str, Any]:
        genre_counts: dict[str, int] = {}
        tag_counts: dict[str, int] = {}
        for items in self.genre_lists:
            for item in items:
                genre_counts[item] = genre_counts.get(item, 0) + 1
        for items in self.tag_lists:
            for item in items:
                tag_counts[item] = tag_counts.get(item, 0) + 1
        genres = [term for term, _ in sorted(genre_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:40]]
        tags = [term for term, _ in sorted(tag_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:80]]
        price_upper = float(max(1.0, min(100.0, np.quantile(self.price_col, 0.99))))
        years = self.year_col[self.year_col > 0]
        year_bounds = (int(years.min()), int(years.max())) if len(years) else (2000, 2025)
        return {
            "genres": genres,
            "tags": tags,
            "price_upper": price_upper,
            "year_bounds": year_bounds,
        }

    # ------------------------------------------------------------------
    # Lookups
    # ------------------------------------------------------------------
    def row_for_appid(self, appid: int) -> Optional[int]:
        return self.appid_to_row.get(int(appid))

    def game_summary(self, appid: int) -> Optional[GameSummary]:
        row_id = self.row_for_appid(appid)
        if row_id is None:
            return None
        screenshots = [url for url in self.screenshots_col[row_id].split(",") if url]
        return GameSummary(
            appid=int(self.appid_col[row_id]),
            name=self.name_col[row_id],
            header_image=self.header_col[row_id],
            screenshots=screenshots,
            genres=self.genre_lists[row_id],
            tags=self.tag_lists[row_id],
            price=float(self.price_col[row_id]),
            bayes_rating=float(self.bayes_col[row_id]),
            total_reviews=int(self.reviews_col[row_id]),
            release_year=int(self.year_col[row_id]),
            description=self.description_col[row_id],
            windows=bool(self.windows_col[row_id]),
            mac=bool(self.mac_col[row_id]),
            linux=bool(self.linux_col[row_id]),
        )

    def display_name(self, model_name: str) -> str:
        config = self.models.get(model_name)
        return config.display_name if config else model_name

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    def _top_neighbors(self, matrix: SparseMatrix, row_id: int, k: int) -> tuple[np.ndarray, np.ndarray]:
        k = max(1, min(int(k), matrix.n_rows - 1))
        q_indices, q_data = matrix.row(row_id)
        scores = matrix.dot_sparse(q_indices, q_data)
        scores[row_id] = -np.inf
        if k < len(scores):
            threshold = np.partition(scores, len(scores) - k)[len(scores) - k]
            above = np.flatnonzero(scores > threshold)
            tied = np.flatnonzero(scores == threshold)
            tied = tied[np.argsort(self.appid_col[tied], kind="stable")]
            top = np.concatenate([above, tied[: k - len(above)]])
        else:
            top = np.arange(len(scores))
        sims = np.clip(scores[top], 0.0, 1.0)
        order = np.lexsort((self.appid_col[top], -sims))
        return top[order], sims[order]

    def _content_candidates(self, row_id: int, k: int) -> list[Candidate]:
        rows, sims = self._top_neighbors(self.content_matrix, row_id, k)
        return [Candidate(appid=int(self.appid_col[row]), content_sim=float(sim)) for row, sim in zip(rows, sims)]

    def _structured_candidates(self, row_id: int, k: int) -> list[Candidate]:
        rows, sims = self._top_neighbors(self.structured_matrix, row_id, k)
        return [Candidate(appid=int(self.appid_col[row]), structured_sim=float(sim)) for row, sim in zip(rows, sims)]

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    def _compute_final_score(self, cand: Candidate, weights: dict[str, float]) -> float:
        return (
            weights.get("content", 0.0) * cand.content_sim
            + weights.get("structured", 0.0) * cand.structured_sim
            + weights.get("quality", 0.0) * cand.quality_signal
            + weights.get("review_conf", 0.0) * cand.review_confidence
            + weights.get("name", 0.0) * cand.name_similarity
        )

    def _score_hybrid(
        self,
        source_row: Optional[int],
        content_cands: list[Candidate],
        structured_cands: list[Candidate],
        cfg: ModelConfig,
        top_n: int,
    ) -> list[Candidate]:
        merged: dict[int, Candidate] = {}
        for source in (content_cands, structured_cands):
            for cand in source:
                if cand.appid in merged:
                    existing = merged[cand.appid]
                    if cand.content_sim > existing.content_sim:
                        existing.content_sim = cand.content_sim
                    if cand.structured_sim > existing.structured_sim:
                        existing.structured_sim = cand.structured_sim
                else:
                    merged[cand.appid] = Candidate(
                        appid=cand.appid,
                        content_sim=cand.content_sim,
                        structured_sim=cand.structured_sim,
                    )
        limited = list(merged.values())[: self.hybrid_candidate_k]

        quality_values = self.quality_columns.get(cfg.quality_col, self.bayes_col)
        source_name_tokens = self.name_tokens[source_row] if source_row is not None else frozenset()

        for cand in limited:
            row_id = self.appid_to_row.get(cand.appid)
            if row_id is None:
                continue
            cand.quality_signal = float(quality_values[row_id])
            cand.review_confidence = float(self.review_conf_col[row_id])
            cand.name_similarity = (
                token_jaccard(source_name_tokens, self.name_tokens[row_id]) if source_row is not None else 0.0
            )
            cand.score = self._compute_final_score(cand, cfg.weights)

        ranked = [
            cand
            for cand in limited
            if (source_row is None or cand.appid != int(self.appid_col[source_row]))
            and cand.appid in self.appid_to_row
        ]
        ranked.sort(key=lambda c: (-c.score, c.appid))
        return ranked[:top_n]

    def _apply_filters(self, candidates: list[Candidate], filters: Optional[Filters]) -> list[Candidate]:
        if filters is None or not filters.any_active():
            return candidates
        kept: list[Candidate] = []
        for cand in candidates:
            row_id = self.appid_to_row.get(cand.appid)
            if row_id is None:
                continue
            if filters.genres and not all(g.lower() in self.genre_sets[row_id] for g in filters.genres):
                continue
            if filters.tags and not all(t.lower() in self.tag_sets[row_id] for t in filters.tags):
                continue
            if filters.platforms:
                platform_ok = True
                for platform in filters.platforms:
                    if platform == "Windows" and not self.windows_col[row_id]:
                        platform_ok = False
                    elif platform == "Mac" and not self.mac_col[row_id]:
                        platform_ok = False
                    elif platform == "Linux" and not self.linux_col[row_id]:
                        platform_ok = False
                if not platform_ok:
                    continue
            if filters.year_range is not None:
                year = int(self.year_col[row_id])
                if not (int(filters.year_range[0]) <= year <= int(filters.year_range[1])):
                    continue
            price = float(self.price_col[row_id])
            if filters.free_only and price != 0.0:
                continue
            if filters.max_price is not None and price > float(filters.max_price):
                continue
            if filters.min_reviews > 0 and int(self.reviews_col[row_id]) < int(filters.min_reviews):
                continue
            if filters.min_bayes > 0.0 and float(self.bayes_col[row_id]) < float(filters.min_bayes):
                continue
            kept.append(cand)
        return kept

    def _to_recommendations(self, candidates: list[Candidate], source_row: Optional[int]) -> list[Recommendation]:
        out: list[Recommendation] = []
        source_genres = self.genre_sets[source_row] if source_row is not None else frozenset()
        source_tags = self.tag_sets[source_row] if source_row is not None else frozenset()
        for cand in candidates:
            row_id = self.appid_to_row.get(cand.appid)
            if row_id is None:
                continue
            out.append(
                Recommendation(
                    appid=cand.appid,
                    name=self.name_col[row_id],
                    header_image=self.header_col[row_id],
                    genres=self.genre_lists[row_id],
                    tags=self.tag_lists[row_id],
                    price=float(self.price_col[row_id]),
                    bayes_rating=float(self.bayes_col[row_id]),
                    total_reviews=int(self.reviews_col[row_id]),
                    release_year=int(self.year_col[row_id]),
                    score=float(cand.score),
                    content_sim=float(cand.content_sim),
                    structured_sim=float(cand.structured_sim),
                    quality_signal=float(cand.quality_signal),
                    shared_genres=[g for g in self.genre_lists[row_id] if g.lower() in source_genres],
                    shared_tags=[t for t in self.tag_lists[row_id] if t.lower() in source_tags],
                    name_similarity=float(cand.name_similarity),
                )
            )
        return out

    # ------------------------------------------------------------------
    # Public recommendation API
    # ------------------------------------------------------------------
    def recommend_for_game(
        self,
        appid: int,
        model_name: Optional[str] = None,
        num_recs: Optional[int] = None,
        filters: Optional[Filters] = None,
    ) -> list[Recommendation]:
        model_name = model_name or self.selected_model
        cfg = self.models.get(model_name)
        if cfg is None:
            raise ValueError(f"Unknown model: {model_name}")
        row_id = self.row_for_appid(appid)
        if row_id is None:
            return []
        num_recs = int(num_recs or self.top_k)
        over_fetch = max(num_recs, min(50, num_recs * 3))
        content_cands = self._content_candidates(row_id, self.candidate_k)
        structured_cands = self._structured_candidates(row_id, self.candidate_k)
        ranked = self._score_hybrid(row_id, content_cands, structured_cands, cfg, over_fetch)
        ranked = self._apply_filters(ranked, filters)[:num_recs]
        return self._to_recommendations(ranked, row_id)

    def recommend_for_profile(
        self,
        ratings: dict[int, float],
        model_name: Optional[str] = None,
        num_recs: Optional[int] = None,
        filters: Optional[Filters] = None,
    ) -> list[Recommendation]:
        model_name = model_name or self.selected_model
        cfg = self.models.get(model_name)
        if cfg is None:
            raise ValueError(f"Unknown model: {model_name}")
        if not ratings:
            return []
        num_recs = int(num_recs or self.top_k)
        over_fetch = max(num_recs, min(60, num_recs * 3))

        content_acc: dict[int, float] = {}
        structured_acc: dict[int, float] = {}
        rated_appids = {int(appid) for appid in ratings.keys()}

        for appid, rating in ratings.items():
            weight = float(rating) - self.user_rating_neutral
            if weight == 0.0:
                continue
            row_id = self.row_for_appid(int(appid))
            if row_id is None:
                continue
            for cand in self._content_candidates(row_id, self.candidate_k):
                if cand.appid in rated_appids:
                    continue
                content_acc[cand.appid] = content_acc.get(cand.appid, 0.0) + weight * cand.content_sim
            for cand in self._structured_candidates(row_id, self.candidate_k):
                if cand.appid in rated_appids:
                    continue
                structured_acc[cand.appid] = structured_acc.get(cand.appid, 0.0) + weight * cand.structured_sim

        merged_appids = set(content_acc) | set(structured_acc)
        if not merged_appids:
            return []
        content_list = [Candidate(appid=aid, content_sim=content_acc.get(aid, 0.0)) for aid in merged_appids]
        structured_list = [Candidate(appid=aid, structured_sim=structured_acc.get(aid, 0.0)) for aid in merged_appids]
        ranked = self._score_hybrid(None, content_list, structured_list, cfg, over_fetch + len(rated_appids))
        ranked = [cand for cand in ranked if cand.appid not in rated_appids]
        ranked = self._apply_filters(ranked, filters)[:num_recs]
        return self._to_recommendations(ranked, None)

    # ------------------------------------------------------------------
    # Browse search and filters
    # ------------------------------------------------------------------
    def search_games(
        self,
        query: str = "",
        filters: Optional[Filters] = None,
        limit: int = 36,
    ) -> list[int]:
        filters = filters or Filters()
        mask = np.ones(len(self.games), dtype=bool)
        q = (query or "").strip().lower()
        if q:
            names = self.games["Name"].astype(str).str.lower()
            mask &= names.str.contains(re.escape(q), regex=True, na=False).to_numpy()
        if filters.genres:
            for genre in filters.genres:
                mask &= np.array([genre.lower() in s for s in self.genre_sets], dtype=bool)
        if filters.tags:
            for tag in filters.tags:
                mask &= np.array([tag.lower() in s for s in self.tag_sets], dtype=bool)
        if filters.platforms:
            for platform in filters.platforms:
                if platform == "Windows":
                    mask &= self.windows_col
                elif platform == "Mac":
                    mask &= self.mac_col
                elif platform == "Linux":
                    mask &= self.linux_col
        if filters.year_range is not None:
            mask &= (self.year_col >= int(filters.year_range[0])) & (self.year_col <= int(filters.year_range[1]))
        if filters.free_only:
            mask &= self.price_col == 0.0
        if filters.max_price is not None:
            mask &= self.price_col <= float(filters.max_price)
        if filters.min_reviews > 0:
            mask &= self.reviews_col >= int(filters.min_reviews)
        if filters.min_bayes > 0.0:
            mask &= self.bayes_col >= float(filters.min_bayes)

        rows = np.flatnonzero(mask)
        if len(rows) == 0:
            return []
        order = np.lexsort((self.appid_col[rows], -self.reviews_col[rows], -self.bayes_col[rows]))
        rows = rows[order][:limit]
        return [int(self.appid_col[row]) for row in rows]

    def count_matching(self, query: str = "", filters: Optional[Filters] = None) -> int:
        return len(self.search_games(query, filters, limit=10_000_000))
