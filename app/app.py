"""Steam Recommender Streamlit app (legacy web interface).

Purpose
-------
Serve Steam game recommendations from the pre-built artifacts produced by
Notebook 3. This module is the single entry point for ``streamlit run app.py``
and contains the UI plus the glue layer that wires together the cached
artifact loaders, candidate retrieval, hybrid scoring, and the optional
rerankers.

The native PySide6 desktop application in ``app/desktop/`` is the primary
interface; this Streamlit app is kept as a browser-based alternative and uses
the same exported artifacts.

Two modes
---------
1. **Similar-game mode** — the user picks a source game via Game_Selector and
   the app returns the top-N most similar games using the content-based
   nearest-neighbor model, the structured nearest-neighbor model, and the
   hybrid / reranker scoring layer on top.
2. **User-profile (For You) mode** — the user rates one or more games and the
   app aggregates per-rated-game candidates into a single ranked list,
   weighting each contribution by ``rating - user_rating_neutral``.

Artifact location convention
----------------------------
The runtime artifacts (``games_app_table.parquet``, ``model_metadata.json``,
the ``*.joblib`` models, the leaderboard ``*.csv`` files) sit **directly next
to this ``app.py``** in the ``app/`` folder, so ``ARTIFACTS_DIR`` is
``Path(__file__).resolve().parent``. This keeps ``streamlit run app.py``
working regardless of the current working directory.
"""

# ======================================================================
# Section 0: Imports and constants
# ======================================================================

# Standard library
import math
import re
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

# Third-party
import numpy as np
import pandas as pd
import joblib
import streamlit as st

# --- Artifact directory ------------------------------------------------
# Runtime artifacts live at the same directory level as ``app.py`` itself
# (the workspace root), not inside a nested ``artifacts_recommender/``
# subfolder. Using ``Path(__file__).resolve().parent`` ensures every
# artifact path resolves correctly regardless of the current working
# directory ``streamlit run`` was invoked from.
ARTIFACTS_DIR: Path = Path(__file__).resolve().parent

# --- Data / metadata files ---------------------------------------------
GAMES_FILE: Path = ARTIFACTS_DIR / "games_app_table.parquet"
METADATA_FILE: Path = ARTIFACTS_DIR / "model_metadata.json"

# --- Content nearest-neighbor artifacts (TF-IDF over genres/tags/name) -
CONTENT_MATRIX_FILE: Path = (
    ARTIFACTS_DIR / "03_genre_tag_name_tfidf_cosine_feature_matrix.joblib"
)
CONTENT_NN_FILE: Path = (
    ARTIFACTS_DIR / "03_genre_tag_name_tfidf_cosine_nearest_neighbors.joblib"
)
CONTENT_VEC_FILE: Path = (
    ARTIFACTS_DIR / "03_genre_tag_name_tfidf_cosine_vectorizer.joblib"
)

# --- Structured nearest-neighbor artifacts -----------------------------
STRUCTURED_MATRIX_FILE: Path = ARTIFACTS_DIR / "06_structured_knn_feature_matrix.joblib"
STRUCTURED_NN_FILE: Path = ARTIFACTS_DIR / "06_structured_knn_nearest_neighbors.joblib"

# --- Reranker artifacts ------------------------------------------------
SUPERVISED_RERANKER_FILE: Path = ARTIFACTS_DIR / "supervised_lightgbm_reranker.joblib"
MLP_RERANKER_FILE: Path = ARTIFACTS_DIR / "mlp_neural_reranker.joblib"

# --- Leaderboard CSVs --------------------------------------------------
LEADERBOARD_FILE: Path = ARTIFACTS_DIR / "model_leaderboard.csv"
SELECTABLE_LEADERBOARD_FILE: Path = ARTIFACTS_DIR / "selectable_model_leaderboard.csv"

# --- UI constants ------------------------------------------------------
PLACEHOLDER_IMAGE_URL: str = "https://via.placeholder.com/460x215?text=No+Image"
HEADER_IMAGE_COL: str = "Header image"
GRID_COLS: int = 3
BROWSE_STATE_KEYS: tuple[str, ...] = (
    "source_appid",
    "browse_search_query",
    "browse_filter_genres",
    "browse_filter_tags",
    "browse_filter_platforms",
    "browse_filter_year_range",
    "browse_filter_free",
    "browse_filter_price_enabled",
    "browse_filter_max_price",
    "browse_filter_min_reviews",
    "browse_filter_min_bayes",
)
PLATFORM_COLUMNS: tuple[str, ...] = ("Windows", "Mac", "Linux")
MODEL_TITLES: dict[str, str] = {
    "07_hybrid_content": "Hybrid — Content",
    "08_hybrid_balanced": "Hybrid — Balanced",
    "09_hybrid_quality": "Hybrid — Quality",
    "10_supervised_reranker": "Supervised LightGBM",
    "11_mlp_reranker": "MLP Neural Reranker",
}


# --- Typed exceptions --------------------------------------------------
# These are imported by every loader/validator in later sections and
# converted to ``st.error`` at UI boundaries. Keeping them colocated in
# Section 0 avoids circular imports between loaders and validators.
class ArtifactError(Exception):
    """Raised when a pipeline artifact cannot be read/parsed/deserialized.

    Parameters
    ----------
    name:
        Human-readable artifact name (typically the file name).
    op:
        Which stage failed: ``"read"`` (I/O), ``"parse"`` (e.g. JSON), or
        ``"deserialize"`` (e.g. ``joblib.load``).
    cause:
        The underlying exception that triggered this error.
    """

    def __init__(
        self,
        name: str,
        op: Literal["read", "parse", "deserialize"],
        cause: Exception,
    ) -> None:
        self.name = name
        self.op = op
        self.cause = cause
        super().__init__(f"{op} of {name} failed: {cause}")


class MetadataError(Exception):
    """Raised when a required metadata field is missing or malformed.

    Parameters
    ----------
    field:
        The metadata field name (e.g. ``"neutral_rating"``).
    problem:
        Short description of what is wrong with the field.
    """

    def __init__(self, field: str, problem: str) -> None:
        self.field = field
        self.problem = problem
        super().__init__(f"metadata field {field!r}: {problem}")


# ======================================================================
# Section 1: Artifact loading (Artifact_Loader)
# ======================================================================


@st.cache_data(show_spinner=False)
def load_games_table() -> pd.DataFrame:
    """Load the Games_Table DataFrame from ``games_app_table.parquet``.

    Reads the parquet file at :data:`GAMES_FILE` via :func:`pandas.read_parquet`
    and returns the resulting :class:`pandas.DataFrame`. The function takes no
    arguments so that Streamlit's ``@st.cache_data`` keys the cache by function
    identity: the first call in a session performs the disk read, and every
    subsequent call in the same session returns the cached DataFrame without
    touching the filesystem.

    Returns
    -------
    pandas.DataFrame
        The full ``games_app_table`` DataFrame as stored in the parquet file.
        Column dtypes, index, and row order are preserved verbatim.

    Raises
    ------
    ArtifactError
        Any failure is wrapped as an :class:`ArtifactError` whose ``name`` is
        ``"games_app_table.parquet"`` and whose ``op`` classifies the failure:

        * ``op="read"`` — the file could not be opened or read. This includes
          :class:`FileNotFoundError` (missing file) and any other
          :class:`OSError` / :class:`IOError` (permission denied, I/O error,
          etc.) raised before parquet parsing begins.
        * ``op="parse"`` — the file was opened successfully but
          :func:`pandas.read_parquet` failed while decoding its contents
          (malformed parquet, pyarrow errors, deserialization failures, etc.).

        The underlying exception is available via the ``cause`` attribute and
        is chained via :pep:`3134` ``raise ... from cause``.
    """
    try:
        return pd.read_parquet(GAMES_FILE)
    except OSError as cause:
        # FileNotFoundError is a subclass of OSError; IOError is an alias of
        # OSError in Python 3. Everything classified as an OS/IO failure maps
        # to op="read" per the loader contract.
        raise ArtifactError("games_app_table.parquet", "read", cause) from cause
    except Exception as cause:
        # Parse / deserialization failures raised by pd.read_parquet (or the
        # underlying pyarrow engine) after the file has been opened
        # successfully — malformed parquet, schema errors, etc.
        raise ArtifactError("games_app_table.parquet", "parse", cause) from cause


@st.cache_data(show_spinner=False)
def load_leaderboards() -> dict[str, Optional[pd.DataFrame]]:
    """Load the two leaderboard CSVs into a name → DataFrame mapping.

    Reads both :data:`LEADERBOARD_FILE` (``model_leaderboard.csv``) and
    :data:`SELECTABLE_LEADERBOARD_FILE` (``selectable_model_leaderboard.csv``)
    with :func:`pandas.read_csv` and returns a dictionary keyed by the logical
    leaderboard names expected by the UI layer. Each entry is independent: a
    failure to locate one file does not prevent the other from loading.

    The two files are optional from the app's point of view — the UI surfaces
    an ``st.warning`` for any missing leaderboard rather than failing outright
    (Requirement 13.3). Parse failures, however, are considered corrupt
    artifacts and bubble up as :class:`ArtifactError` so the UI can render an
    ``st.error`` for that specific file while still rendering the other.

    Returns
    -------
    dict[str, Optional[pandas.DataFrame]]
        Mapping with exactly two keys:

        * ``"model_leaderboard"`` — contents of ``model_leaderboard.csv`` as
          a :class:`pandas.DataFrame`, or ``None`` if the file is missing or
          unreadable at the OS level.
        * ``"selectable_model_leaderboard"`` — contents of
          ``selectable_model_leaderboard.csv`` as a :class:`pandas.DataFrame`,
          or ``None`` if the file is missing or unreadable at the OS level.

        Column order and row order are preserved verbatim from the CSV files
        (Requirement 13.2).

    Raises
    ------
    ArtifactError
        If either CSV is present and readable but fails to parse, an
        :class:`ArtifactError` is raised with ``name`` set to the file's
        base name and ``op="parse"``. The missing-file and OS-read branches
        instead return ``None`` in the corresponding dictionary slot so the
        UI can render a warning (Requirements 13.3–13.5).
    """
    result: dict[str, Optional[pd.DataFrame]] = {}
    for path, key in (
        (LEADERBOARD_FILE, "model_leaderboard"),
        (SELECTABLE_LEADERBOARD_FILE, "selectable_model_leaderboard"),
    ):
        if not path.exists():
            # Missing file → UI will render an st.warning naming the file
            # (Requirement 13.3). This is the expected "absent artifact"
            # branch, not an error, so we simply record None.
            result[key] = None
            continue
        try:
            result[key] = pd.read_csv(path)
        except OSError:
            # File exists per the ``exists()`` check above but became
            # unreadable (permission flip, race with unlink, transient I/O
            # failure). Treat the same as missing: UI surfaces a warning and
            # skips rendering that leaderboard.
            result[key] = None
        except Exception as cause:
            # Any non-OS failure raised by pandas' CSV parser — malformed
            # CSV, tokenize errors, dtype inference failures, etc. — is a
            # true parse failure and escalates to ArtifactError. The UI
            # layer's per-file try/except converts this into st.error while
            # still rendering the other leaderboard (Requirement 13.5).
            raise ArtifactError(path.name, "parse", cause) from cause
    return result


@st.cache_resource(show_spinner=False)
def load_content_nn() -> tuple[Any, Any, Any]:
    """Load the Content_NN artifacts.

    Returns the 3-tuple ``(feature_matrix, nearest_neighbors, vectorizer)`` from
    the ``03_genre_tag_name_tfidf_cosine_*.joblib`` files. The NearestNeighbors
    index is rebuilt from the feature matrix when its joblib file is absent
    (Notebook 3 no longer exports the index because it duplicates the matrix).
    Uses ``st.cache_resource`` because the feature matrix is a sparse
    ``csr_matrix`` and the NN index is a fitted sklearn model, neither of which
    should be re-hashed by ``st.cache_data``.

    Raises
    ------
    ArtifactError
        ``op="read"`` if a required file is missing or unreadable,
        ``op="deserialize"`` if ``joblib.load`` fails on any of them.
    """
    matrix = _joblib_load(CONTENT_MATRIX_FILE)
    return (
        matrix,
        _load_or_rebuild_nn(matrix, CONTENT_NN_FILE),
        _joblib_load(CONTENT_VEC_FILE),
    )


@st.cache_resource(show_spinner=False)
def load_structured_nn() -> tuple[Any, Any]:
    """Load the Structured_NN artifacts.

    Returns ``(feature_matrix, nearest_neighbors)`` from the
    ``06_structured_knn_*.joblib`` files. The NearestNeighbors index is rebuilt
    from the feature matrix when its joblib file is absent. Same caching/error
    contract as :func:`load_content_nn`.
    """
    matrix = _joblib_load(STRUCTURED_MATRIX_FILE)
    return (
        matrix,
        _load_or_rebuild_nn(matrix, STRUCTURED_NN_FILE),
    )


def _load_or_rebuild_nn(matrix: Any, nn_path: Path) -> Any:
    """Load a saved NearestNeighbors index or rebuild it from the matrix."""
    if nn_path.exists():
        return _joblib_load(nn_path)
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(
        metric="cosine",
        algorithm="brute",
        n_neighbors=251,
        n_jobs=-1,
    )
    nn.fit(matrix)
    return nn


@st.cache_resource(show_spinner=False)
def load_reranker(kind: Literal["supervised", "mlp"]) -> Any:
    """Load a reranker model on demand.

    Called only when the pre-saved prediction column is absent or contains a
    null value for at least one candidate in the current request.

    Parameters
    ----------
    kind:
        ``"supervised"`` loads ``supervised_lightgbm_reranker.joblib``;
        ``"mlp"`` loads ``mlp_neural_reranker.joblib``.

    Raises
    ------
    ArtifactError
        ``op="read"`` if the file is missing/unreadable, ``op="deserialize"``
        if ``joblib.load`` fails.
    """
    if kind == "supervised":
        return _joblib_load(SUPERVISED_RERANKER_FILE)
    if kind == "mlp":
        return _joblib_load(MLP_RERANKER_FILE)
    raise ValueError(f"unknown reranker kind: {kind!r}")


def _joblib_load(path: Path) -> Any:
    """Internal helper: ``joblib.load(path)`` with typed error wrapping."""
    if not path.exists():
        raise ArtifactError(path.name, "read", FileNotFoundError(str(path)))
    try:
        return joblib.load(path)
    except OSError as cause:
        raise ArtifactError(path.name, "read", cause) from cause
    except Exception as cause:  # noqa: BLE001 — want to wrap anything joblib raises
        raise ArtifactError(path.name, "deserialize", cause) from cause


# ======================================================================
# Section 2: Metadata handling (Metadata_Reader)
# ======================================================================
_WEIGHT_KEYS: tuple[str, ...] = ("content", "structured", "quality", "review_conf", "name")
# Weight keys consumed by the hybrid scorer. Metadata is intentionally not used.


@dataclass(frozen=True)
class ModelConfig:
    """Validated per-model configuration resolved from ``model_metadata.json``."""

    model_name: str
    content_model: str
    structured_model: str
    quality_col: str
    weights: dict[str, float]   # keys: content, structured, quality, review_conf, name
    is_reranker: bool
    reranker_kind: Optional[Literal["supervised", "mlp"]]


@st.cache_data(show_spinner=False)
def load_metadata() -> dict:
    """Load and parse ``model_metadata.json``.

    Raises :class:`ArtifactError` on I/O failures (``op="read"``) and JSON
    parse failures (``op="parse"``).
    """
    try:
        with METADATA_FILE.open("r", encoding="utf-8") as fh:
            raw = fh.read()
    except OSError as cause:
        raise ArtifactError("model_metadata.json", "read", cause) from cause
    try:
        return json.loads(raw)
    except Exception as cause:  # noqa: BLE001
        raise ArtifactError("model_metadata.json", "parse", cause) from cause


def resolve_model_config(meta: dict, model_name: str) -> ModelConfig:
    """Build and validate a :class:`ModelConfig` for ``model_name``.

    Validates the fields required by Requirements 2.1–2.10. Raises
    :class:`MetadataError` naming the offending field when validation fails.
    The returned ``weights`` dict contains only the keys consumed by the
    hybrid scorer (``metadata`` is intentionally dropped per Req 8.4).
    """
    selectable = meta.get("selectable_models")
    if not isinstance(selectable, list) or len(selectable) == 0:
        raise MetadataError("selectable_models", "must be a non-empty list")
    if model_name not in selectable:
        raise MetadataError(
            "selectable_models",
            f"model {model_name!r} is not among selectable_models",
        )

    for key in ("candidate_k", "hybrid_candidate_k"):
        value = meta.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or not (1 <= value <= 10000):
            raise MetadataError(key, f"must be an integer in [1, 10000], got {value!r}")

    top_k = meta.get("top_k")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise MetadataError("top_k", f"must be a positive integer, got {top_k!r}")

    scale = meta.get("user_rating_scale")
    if (
        not isinstance(scale, (list, tuple))
        or len(scale) != 2
        or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in scale)
        or scale[0] >= scale[1]
    ):
        raise MetadataError("user_rating_scale", f"must be [min, max] with min < max, got {scale!r}")

    neutral = meta.get("user_rating_neutral")
    if not isinstance(neutral, (int, float)) or isinstance(neutral, bool) or not (scale[0] <= neutral <= scale[1]):
        raise MetadataError("user_rating_neutral", f"must lie within user_rating_scale, got {neutral!r}")

    hybrid_configs = meta.get("hybrid_configs")
    if not isinstance(hybrid_configs, dict):
        raise MetadataError("hybrid_configs", "must be an object")
    cfg_raw = hybrid_configs.get(model_name)
    if not isinstance(cfg_raw, dict):
        raise MetadataError(f"hybrid_configs.{model_name}", "missing or not an object")

    weights_raw = cfg_raw.get("weights")
    if not isinstance(weights_raw, dict) or len(weights_raw) == 0:
        raise MetadataError(f"hybrid_configs.{model_name}.weights", "missing or empty")

    weights: dict[str, float] = {}
    for key in _WEIGHT_KEYS:
        value = weights_raw.get(key, 0.0)
        try:
            weights[key] = float(value)
        except (TypeError, ValueError):
            weights[key] = 0.0

    quality_col = cfg_raw.get("quality_col")
    if not isinstance(quality_col, str) or not quality_col:
        raise MetadataError(
            f"hybrid_configs.{model_name}.quality_col",
            "must be a non-empty string",
        )

    base_models = cfg_raw.get("base_models") or {}
    content_model = base_models.get("content") or meta.get("best_content_model") or ""
    structured_model = base_models.get("structured") or meta.get("structured_model") or ""

    is_reranker = model_name in ("10_supervised_reranker", "11_mlp_reranker")
    reranker_kind: Optional[Literal["supervised", "mlp"]] = None
    if model_name == "10_supervised_reranker":
        reranker_kind = "supervised"
    elif model_name == "11_mlp_reranker":
        reranker_kind = "mlp"

    return ModelConfig(
        model_name=model_name,
        content_model=content_model,
        structured_model=structured_model,
        quality_col=quality_col,
        weights=weights,
        is_reranker=is_reranker,
        reranker_kind=reranker_kind,
    )


# ======================================================================
# Section 3: Candidate retrieval (Content_NN + Structured_NN)
# ======================================================================
@dataclass
class Candidate:
    """A single recommendation candidate.

    Numeric fields default to ``0.0`` so missing/null features can be
    substituted without special-casing (Requirement 8.2).
    """

    appid: int
    content_sim: float = 0.0
    structured_sim: float = 0.0
    quality_signal: float = 0.0
    review_confidence: float = 0.0
    name_similarity: float = 0.0
    score: float = 0.0


def _clamp_unit(value: float) -> float:
    """Clamp a value to the inclusive range ``[0.0, 1.0]``."""
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _validate_candidate_k(candidate_k: Any, *, artifact_label: str) -> Optional[int]:
    """Return a validated ``candidate_k`` or ``None`` if invalid.

    On invalid input, surfaces an ``st.error`` naming the bad value
    (Requirements 6.4, 7.6). ``artifact_label`` is used to make the error
    message attributable to the Content or Structured side.
    """
    if (
        not isinstance(candidate_k, int)
        or isinstance(candidate_k, bool)
        or candidate_k < 1
        or candidate_k > 10000
    ):
        st.error(
            f"Invalid candidate_k for {artifact_label}: {candidate_k!r} "
            "(must be an integer in [1, 10000])."
        )
        return None
    return candidate_k


def _query_nn(
    source_appid: int,
    games: pd.DataFrame,
    feature_matrix: Any,
    nn_index: Any,
    candidate_k: int,
    similarity_field: Literal["content_sim", "structured_sim"],
    artifact_label: str,
) -> list[Candidate]:
    """Shared NN-query helper used by content and structured candidate retrieval."""
    validated_k = _validate_candidate_k(candidate_k, artifact_label=artifact_label)
    if validated_k is None:
        return []

    # Locate the source row by exact AppID match.
    matches = games.index[games["AppID"] == source_appid]
    if len(matches) == 0:
        st.warning(
            f"{artifact_label}: source AppID {source_appid} not found in feature matrix."
        )
        return []
    row_idx = int(matches[0])
    n_rows = feature_matrix.shape[0]
    if row_idx < 0 or row_idx >= n_rows:
        st.warning(
            f"{artifact_label}: source AppID {source_appid} row index {row_idx} out of range."
        )
        return []

    effective_k = min(validated_k, n_rows)
    query_vector = feature_matrix[row_idx]
    try:
        distances, indices = nn_index.kneighbors(query_vector, n_neighbors=effective_k)
    except Exception as cause:  # noqa: BLE001
        st.error(f"{artifact_label}: nearest-neighbor query failed: {cause}")
        return []

    candidates: list[Candidate] = []
    # sklearn returns a 2D array; flatten the first (and only) query row.
    appid_col = games["AppID"].to_numpy()
    for dist, idx in zip(distances[0], indices[0]):
        if idx < 0 or idx >= n_rows:
            continue
        cand_appid = int(appid_col[idx])
        if cand_appid == source_appid:
            continue
        sim = _clamp_unit(1.0 - float(dist))
        cand = Candidate(appid=cand_appid)
        setattr(cand, similarity_field, sim)
        candidates.append(cand)

    # Sort by descending similarity, ascending AppID as tiebreaker.
    candidates.sort(key=lambda c: (-getattr(c, similarity_field), c.appid))
    return candidates


def get_content_candidates(
    source_appid: int,
    games: pd.DataFrame,
    content_matrix: Any,
    content_nn: Any,
    candidate_k: int,
) -> list[Candidate]:
    """Query Content_NN for neighbors of the given source AppID.

    Returns an ordered list of :class:`Candidate` with ``content_sim`` populated;
    all other numeric fields remain at their ``0.0`` defaults.
    """
    return _query_nn(
        source_appid=source_appid,
        games=games,
        feature_matrix=content_matrix,
        nn_index=content_nn,
        candidate_k=candidate_k,
        similarity_field="content_sim",
        artifact_label="Content_NN",
    )


def get_structured_candidates(
    source_appid: int,
    games: pd.DataFrame,
    structured_matrix: Any,
    structured_nn: Any,
    candidate_k: int,
) -> list[Candidate]:
    """Query Structured_NN for neighbors of the given source AppID.

    Returns an ordered list of :class:`Candidate` with ``structured_sim``
    populated.
    """
    return _query_nn(
        source_appid=source_appid,
        games=games,
        feature_matrix=structured_matrix,
        nn_index=structured_nn,
        candidate_k=candidate_k,
        similarity_field="structured_sim",
        artifact_label="Structured_NN",
    )


# ======================================================================
# Section 4: Hybrid scoring + reranker integration (Hybrid_Scorer)
# ======================================================================
def _warn_missing_column_once(column: str, model_name: str) -> None:
    """Show an ``st.warning`` for a missing ``Games_Table`` column once per session.

    Uses ``st.session_state["_warned_columns"]`` (a set) so each missing column
    surfaces at most once per Streamlit session (Requirement 14.3).
    """
    try:
        warned = st.session_state.setdefault("_warned_columns", set())
    except Exception:  # noqa: BLE001 — session_state unavailable in unit tests
        return
    key = f"{model_name}:{column}"
    if key in warned:
        return
    warned.add(key)
    st.warning(
        f"Column {column!r} is missing from Games_Table for model {model_name!r}; "
        "substituting 0.0 for affected candidates."
    )


def _safe_float(value: Any) -> float:
    """Coerce ``value`` to ``float``; return ``0.0`` for None/NaN/non-numeric."""
    if value is None:
        return 0.0
    try:
        f = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(f):
        return 0.0
    return f


def _lookup_appid_row(games: pd.DataFrame, appid: int) -> Optional[pd.Series]:
    """Return the first row in ``games`` with ``AppID == appid`` or ``None``."""
    matches = games.index[games["AppID"] == appid]
    if len(matches) == 0:
        return None
    return games.loc[matches[0]]


def _compute_final_score(cand: Candidate, weights: dict[str, float]) -> float:
    """Weighted sum per Requirement 8.2 — ``metadata`` weight never contributes."""
    return (
        weights.get("content", 0.0) * cand.content_sim
        + weights.get("structured", 0.0) * cand.structured_sim
        + weights.get("quality", 0.0) * cand.quality_signal
        + weights.get("review_conf", 0.0) * cand.review_confidence
        + weights.get("name", 0.0) * cand.name_similarity
    )


def score_hybrid(
    source_appid: Optional[int],
    source_name: Optional[str],
    content_cands: list[Candidate],
    structured_cands: list[Candidate],
    games: pd.DataFrame,
    cfg: ModelConfig,
    hybrid_candidate_k: int,
    top_n: int,
) -> list[Candidate]:
    """Combine content + structured candidates into a ranked recommendation list.

    Implements the union/dedupe/cap logic (Req 8.1), weighted-sum scoring
    (Req 8.2, 8.3), metadata-weight exclusion (Req 8.4), and
    descending-score / ascending-AppID ordering (Req 8.5). Missing features
    are substituted with ``0.0`` (Req 14.3).
    """
    if not isinstance(hybrid_candidate_k, int) or isinstance(hybrid_candidate_k, bool):
        st.error(f"hybrid_candidate_k must be an integer, got {hybrid_candidate_k!r}.")
        return []
    hybrid_candidate_k = max(1, min(1000, hybrid_candidate_k))
    if not isinstance(top_n, int) or isinstance(top_n, bool):
        st.error(f"top_n must be an integer, got {top_n!r}.")
        return []
    top_n = max(1, min(50, top_n))

    # Union by AppID preserving first occurrence (content-first, then structured).
    merged: dict[int, Candidate] = {}
    for src in (content_cands, structured_cands):
        for cand in src:
            if cand.appid in merged:
                # Merge similarity values so we don't lose the second side's signal.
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
            if len(merged) >= hybrid_candidate_k and cand.appid not in merged:
                break

    # Cap strictly to hybrid_candidate_k (union order = insertion order).
    limited = list(merged.values())[:hybrid_candidate_k]

    # Populate per-candidate features from Games_Table.
    quality_col_missing = cfg.quality_col not in games.columns
    if quality_col_missing:
        _warn_missing_column_once(cfg.quality_col, cfg.model_name)
    review_col_missing = "review_confidence" not in games.columns
    if review_col_missing:
        _warn_missing_column_once("review_confidence", cfg.model_name)

    for cand in limited:
        if source_appid is not None and cand.appid == source_appid:
            continue
        row = _lookup_appid_row(games, cand.appid)
        if row is None:
            continue
        cand.quality_signal = (
            0.0 if quality_col_missing else _safe_float(row.get(cfg.quality_col))
        )
        cand.review_confidence = (
            0.0 if review_col_missing else _safe_float(row.get("review_confidence"))
        )
        cand.name_similarity = compute_name_similarity(
            source_name, row.get("Name")
        )
        cand.score = _compute_final_score(cand, cfg.weights)

    # Exclude the source AppID and any candidate that never got populated.
    ranked = [
        c for c in limited
        if (source_appid is None or c.appid != source_appid)
        and _lookup_appid_row(games, c.appid) is not None
    ]
    ranked.sort(key=lambda c: (-c.score, c.appid))
    return ranked[:top_n]


def score_reranker(
    source_appid: Optional[int],
    source_name: Optional[str],
    candidates: list[Candidate],
    games: pd.DataFrame,
    cfg: ModelConfig,
    top_n: int,
) -> list[Candidate]:
    """Apply a reranker model's quality signal and re-score.

    Short-circuits to the pre-saved ``cfg.quality_col`` column when it is
    present and non-null for every candidate (Req 9.3, 9.4). Falls back to
    loading the reranker joblib and calling ``predict`` when the pre-saved
    column is missing or has any null (Req 9.5). On load/predict failure the
    function returns ``[]`` and surfaces an ``st.error`` (Req 9.6).
    """
    if not cfg.is_reranker or cfg.reranker_kind is None:
        return candidates[:top_n]

    quality_col = cfg.quality_col
    if quality_col in games.columns:
        # Gather the pre-saved values per candidate.
        all_present = True
        values: dict[int, float] = {}
        for cand in candidates:
            row = _lookup_appid_row(games, cand.appid)
            if row is None:
                all_present = False
                break
            raw = row.get(quality_col)
            if raw is None or (isinstance(raw, float) and math.isnan(raw)):
                all_present = False
                break
            values[cand.appid] = float(raw)
        if all_present:
            for cand in candidates:
                cand.quality_signal = values[cand.appid]
                cand.score = _compute_final_score(cand, cfg.weights)
            candidates.sort(key=lambda c: (-c.score, c.appid))
            return candidates[:top_n]

    # Fallback: load the reranker and predict on the candidate rows.
    try:
        model = load_reranker(cfg.reranker_kind)
    except ArtifactError as err:
        st.error(f"Reranker {cfg.model_name} unavailable: {err}")
        return []

    try:
        # Build a feature frame keyed by the numeric columns of Games_Table
        # for the candidate AppIDs. The reranker was trained on numeric
        # features only; we pass the candidate rows and let predict fail
        # fast if the schema mismatches.
        appids = [c.appid for c in candidates]
        cand_rows = games[games["AppID"].isin(appids)].set_index("AppID").loc[appids]
        numeric_cols = cand_rows.select_dtypes(include=[np.number]).columns
        predictions = model.predict(cand_rows[numeric_cols].to_numpy())
    except Exception as cause:  # noqa: BLE001
        st.error(f"Reranker {cfg.model_name} prediction failed: {cause}")
        return []

    for cand, pred in zip(candidates, predictions):
        cand.quality_signal = float(pred)
        cand.score = _compute_final_score(cand, cfg.weights)
    candidates.sort(key=lambda c: (-c.score, c.appid))
    return candidates[:top_n]


# ======================================================================
# Section 5: User-profile aggregation
# ======================================================================
UserProfile = dict[int, float]
# In-session mapping from AppID to rating.


def aggregate_user_profile(
    profile: UserProfile,
    games: pd.DataFrame,
    content_matrix: Any,
    content_nn: Any,
    structured_matrix: Any,
    structured_nn: Any,
    cfg: ModelConfig,
    candidate_k: int,
    hybrid_candidate_k: int,
    user_rating_neutral: float,
    top_n: int,
) -> list[Candidate]:
    """Aggregate per-rated-game candidates into a single ranked list.

    For each rated game, weights its content and structured similarity
    contributions by ``(rating - user_rating_neutral)`` and sums
    contributions per candidate AppID (Req 11.11). Rated games are excluded
    from the output (Req 11.12).
    """
    if not profile:
        return []

    # Accumulate weighted similarity contributions per candidate AppID.
    content_acc: dict[int, float] = {}
    structured_acc: dict[int, float] = {}
    rated_appids = set(profile.keys())

    for appid, rating in profile.items():
        weight = float(rating) - float(user_rating_neutral)
        if weight == 0.0:
            continue
        content_cands = get_content_candidates(
            appid, games, content_matrix, content_nn, candidate_k
        )
        structured_cands = get_structured_candidates(
            appid, games, structured_matrix, structured_nn, candidate_k
        )
        for cand in content_cands:
            if cand.appid in rated_appids:
                continue
            content_acc[cand.appid] = content_acc.get(cand.appid, 0.0) + weight * cand.content_sim
        for cand in structured_cands:
            if cand.appid in rated_appids:
                continue
            structured_acc[cand.appid] = (
                structured_acc.get(cand.appid, 0.0) + weight * cand.structured_sim
            )

    merged_appids = set(content_acc) | set(structured_acc)
    if not merged_appids:
        return []

    # Build synthetic candidate lists for the hybrid scorer.
    content_list = [
        Candidate(appid=aid, content_sim=content_acc.get(aid, 0.0))
        for aid in merged_appids
    ]
    structured_list = [
        Candidate(appid=aid, structured_sim=structured_acc.get(aid, 0.0))
        for aid in merged_appids
    ]

    ranked = score_hybrid(
        source_appid=None,
        source_name=None,
        content_cands=content_list,
        structured_cands=structured_list,
        games=games,
        cfg=cfg,
        hybrid_candidate_k=hybrid_candidate_k,
        top_n=top_n + len(rated_appids),  # over-fetch so we still hit top_n post-exclude
    )

    # Final exclude-rated pass (defensive).
    filtered = [c for c in ranked if c.appid not in rated_appids]
    if cfg.is_reranker and cfg.reranker_kind is not None:
        filtered = score_reranker(
            source_appid=None,
            source_name=None,
            candidates=filtered,
            games=games,
            cfg=cfg,
            top_n=top_n,
        )
        filtered = [c for c in filtered if c.appid not in rated_appids]
    return filtered[:top_n]


# ======================================================================
# Section 6: UI rendering (sidebar, pages, cards, leaderboards)
# ======================================================================
# Small text / parsing helpers ------------------------------------------
def _normalize_name(value: Optional[str]) -> set[str]:
    """Lowercase, strip punctuation, and split on whitespace into a token set."""
    if not isinstance(value, str) or not value:
        return set()
    cleaned = re.sub(r"[^a-z0-9]+", " ", value.lower())
    return {tok for tok in cleaned.split() if tok}


def compute_name_similarity(src: Optional[Any], cand: Optional[Any]) -> float:
    """Token-overlap Jaccard over normalized names; bounded in ``[0.0, 1.0]``."""
    if src is None or cand is None:
        return 0.0
    a = _normalize_name(str(src))
    b = _normalize_name(str(cand))
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _parse_list_cell(cell: Any) -> list[str]:
    """Parse a ``Genres`` or ``Tags`` cell into a list of trimmed tokens."""
    if cell is None:
        return []
    if isinstance(cell, float) and math.isnan(cell):
        return []
    if isinstance(cell, (list, tuple, set)):
        return [str(x).strip() for x in cell if str(x).strip()]
    if isinstance(cell, np.ndarray):
        return [str(x).strip() for x in cell.tolist() if str(x).strip()]
    text = str(cell).strip()
    if not text:
        return []
    return [t.strip() for t in text.split(",") if t.strip()]


def shared_items(source_cell: Any, cand_cell: Any) -> list[str]:
    """Return the candidate's items that also appear in the source (case-insensitive)."""
    src_tokens = {t.lower() for t in _parse_list_cell(source_cell)}
    if not src_tokens:
        return []
    return [t for t in _parse_list_cell(cand_cell) if t.lower() in src_tokens]


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not (
        isinstance(value, (float, np.floating)) and math.isnan(float(value))
    )


def _price_label(value: Any) -> str:
    if not _is_number(value):
        return "N/A"
    price = float(value)
    return "Free" if price == 0.0 else f"${price:.2f}"


def _rating_stars(rating: float) -> str:
    value = max(1, min(10, int(round(float(rating)))))
    return "★" * value + "☆" * (10 - value)


def human_model_name(model_name: str) -> str:
    """Return a presentation-friendly model name."""
    return MODEL_TITLES.get(str(model_name), str(model_name).replace("_", " ").title())


def _render_image(url: Any) -> None:
    """Render a header image with graceful fallback."""
    if not isinstance(url, str) or not url or not url.startswith(("http://", "https://")):
        st.image(PLACEHOLDER_IMAGE_URL, use_container_width=True)
        return
    try:
        st.image(url, use_container_width=True)
    except Exception:  # noqa: BLE001
        st.image(PLACEHOLDER_IMAGE_URL, use_container_width=True)


def _extract_image_urls(cell: Any) -> list[str]:
    if cell is None:
        return []
    if isinstance(cell, (list, tuple, set)):
        urls: list[str] = []
        for item in cell:
            urls.extend(_extract_image_urls(item))
        return urls
    return re.findall(r"https?://[^\s,;'\"\]\)]+", str(cell))


def _top_terms(games: pd.DataFrame, column: str, limit: int) -> list[str]:
    counts: dict[str, int] = {}
    if column not in games.columns:
        return []
    for cell in games[column].dropna():
        for item in _parse_list_cell(cell):
            counts[item] = counts.get(item, 0) + 1
    return [term for term, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:limit]]


@st.cache_data(show_spinner=False)
def load_browse_filter_data() -> tuple[list[str], list[str], float, tuple[int, int]]:
    games = load_games_table()
    price_series = pd.to_numeric(
        games.get("Price", pd.Series(dtype=float)), errors="coerce"
    ).fillna(0.0)
    upper = float(max(1.0, min(100.0, price_series.quantile(0.99))))
    year_series = pd.to_numeric(
        games.get("release_year", pd.Series(dtype=int)), errors="coerce"
    ).dropna()
    year_series = year_series[year_series > 0]
    if year_series.empty:
        year_bounds = (2000, 2025)
    else:
        year_bounds = (int(year_series.min()), int(year_series.max()))
    return (
        _top_terms(games, "Genres", 40),
        _top_terms(games, "Tags", 80),
        upper,
        year_bounds,
    )


def _format_game_label(row: pd.Series) -> str:
    """Label format: ``"<Name> (AppID <id>, <year>)"`` so duplicate names stay distinct."""
    name = str(row.get("Name") or "Unknown")
    appid = row.get("AppID")
    year = row.get("release_year")
    year_part = str(year) if year not in (None, "", 0) else "Unknown"
    return f"{name} (AppID {appid}, {year_part})"


def build_selector_options(
    games: pd.DataFrame, query: str, max_results: int = 50
) -> list[tuple[str, int]]:
    """Return ``(label, AppID)`` tuples matching ``query`` substring on Name."""
    q = (query or "").strip().lower()
    if not q:
        return []
    mask = games["Name"].astype(str).str.lower().str.contains(
        re.escape(q), regex=True, na=False
    )
    subset = games.loc[mask].head(max_results)
    return [(_format_game_label(row), int(row["AppID"])) for _, row in subset.iterrows()]


# Browse filter dataclass + application ---------------------------------
@dataclass
class BrowseState:
    """Sidebar filters used by the Browse page."""

    genres: list[str]
    tags: list[str]
    platforms: list[str]
    year_range: Optional[tuple[int, int]]
    free_only: bool
    max_price: Optional[float]
    min_reviews: int
    min_bayes: float


def _filter_by_genres_tags_platforms_year(
    subset: pd.DataFrame,
    *,
    genres: list[str],
    tags: list[str],
    platforms: list[str],
    year_range: Optional[tuple[int, int]],
) -> pd.DataFrame:
    if genres:
        for pat in (re.escape(g.lower()) for g in genres):
            subset = subset[
                subset["Genres"].astype(str).str.lower().str.contains(
                    pat, regex=True, na=False
                )
            ]
    if tags:
        for pat in (re.escape(t.lower()) for t in tags):
            subset = subset[
                subset["Tags"].astype(str).str.lower().str.contains(
                    pat, regex=True, na=False
                )
            ]
    for platform in platforms:
        col = platform
        if col in subset.columns:
            subset = subset[subset[col].fillna(False).astype(bool)]
    if year_range is not None and "release_year" in subset.columns:
        lo, hi = year_range
        years = pd.to_numeric(subset["release_year"], errors="coerce")
        subset = subset[(years >= int(lo)) & (years <= int(hi))]
    return subset


def apply_browse_filters(
    games: pd.DataFrame,
    state: BrowseState,
    query: str,
    max_results: int = 36,
) -> pd.DataFrame:
    subset = games
    q = (query or "").strip().lower()
    if q:
        subset = subset[
            subset["Name"].astype(str).str.lower().str.contains(
                re.escape(q), regex=True, na=False
            )
        ]
    subset = _filter_by_genres_tags_platforms_year(
        subset,
        genres=state.genres,
        tags=state.tags,
        platforms=state.platforms,
        year_range=state.year_range,
    )
    if state.free_only:
        subset = subset[pd.to_numeric(subset["Price"], errors="coerce").fillna(0.0) == 0.0]
    if state.max_price is not None:
        subset = subset[
            pd.to_numeric(subset["Price"], errors="coerce").fillna(0.0)
            <= float(state.max_price)
        ]
    if state.min_reviews > 0 and "total_reviews" in subset.columns:
        subset = subset[
            pd.to_numeric(subset["total_reviews"], errors="coerce").fillna(0)
            >= int(state.min_reviews)
        ]
    if state.min_bayes > 0.0 and "bayes_rating" in subset.columns:
        subset = subset[
            pd.to_numeric(subset["bayes_rating"], errors="coerce").fillna(0.0)
            >= float(state.min_bayes)
        ]
    sort_cols = [c for c in ("total_reviews", "bayes_rating") if c in subset.columns]
    if sort_cols:
        subset = subset.sort_values(sort_cols, ascending=False)
    return subset.head(max_results)


def apply_refinement_filters(
    games: pd.DataFrame,
    candidates: list[Candidate],
    *,
    genres: list[str],
    tags: list[str],
    platforms: list[str],
    year_range: Optional[tuple[int, int]],
    free_only: bool,
    max_price: Optional[float],
    min_reviews: int,
    min_bayes: float,
) -> list[Candidate]:
    """Drop candidates whose Games_Table row fails the refinement filters."""
    any_active = any(
        [
            genres,
            tags,
            platforms,
            year_range is not None,
            free_only,
            max_price is not None,
            min_reviews > 0,
            min_bayes > 0.0,
        ]
    )
    if not any_active:
        return candidates
    kept: list[Candidate] = []
    for cand in candidates:
        row = _lookup_appid_row(games, cand.appid)
        if row is None:
            continue
        if genres:
            row_g = {g.lower() for g in _parse_list_cell(row.get("Genres"))}
            if not all(g.lower() in row_g for g in genres):
                continue
        if tags:
            row_t = {t.lower() for t in _parse_list_cell(row.get("Tags"))}
            if not all(t.lower() in row_t for t in tags):
                continue
        if platforms and not all(bool(row.get(p, False)) for p in platforms):
            continue
        if year_range is not None:
            year = pd.to_numeric(row.get("release_year"), errors="coerce")
            if pd.isna(year) or not (int(year_range[0]) <= int(year) <= int(year_range[1])):
                continue
        price = pd.to_numeric(row.get("Price"), errors="coerce")
        price_val = 0.0 if pd.isna(price) else float(price)
        if free_only and price_val != 0.0:
            continue
        if max_price is not None and price_val > float(max_price):
            continue
        if min_reviews > 0:
            reviews = pd.to_numeric(row.get("total_reviews"), errors="coerce")
            if pd.isna(reviews) or int(reviews) < int(min_reviews):
                continue
        if min_bayes > 0.0:
            bayes = pd.to_numeric(row.get("bayes_rating"), errors="coerce")
            if pd.isna(bayes) or float(bayes) < float(min_bayes):
                continue
        kept.append(cand)
    return kept


# Navigation and session-state helpers ----------------------------------
def _select_game(appid: int) -> None:
    """Select a game and jump to the Browse page on the next render."""
    st.session_state["source_appid"] = int(appid)
    st.session_state["pending_page"] = "Browse"
    st.rerun()


def _reset_browse_state() -> None:
    """Clear Browse-page state when navigating away from Browse and returning."""
    for key in BROWSE_STATE_KEYS:
        st.session_state.pop(key, None)


def _clear_selected_game() -> None:
    """Deselect the current game without wiping search or filter state."""
    st.session_state.pop("source_appid", None)
    st.rerun()


# Sidebar ---------------------------------------------------------------
def render_browse_sidebar(games: pd.DataFrame) -> BrowseState:
    """Browse filters in the sidebar. Only shown on the Browse page."""
    st.sidebar.subheader("Browse filters")
    genres, tags, price_upper, year_bounds = load_browse_filter_data()
    year_lo, year_hi = year_bounds

    selected_genres = st.sidebar.multiselect(
        "Genres (all must match)",
        genres,
        key="browse_filter_genres",
    )
    selected_tags = st.sidebar.multiselect(
        "Tags (all must match)",
        tags,
        key="browse_filter_tags",
    )
    selected_platforms = st.sidebar.multiselect(
        "Platforms (all must be supported)",
        list(PLATFORM_COLUMNS),
        key="browse_filter_platforms",
    )
    year_range_value: Optional[tuple[int, int]] = None
    if year_hi > year_lo:
        year_range_value = tuple(
            int(v)
            for v in st.sidebar.slider(
                "Release year",
                min_value=int(year_lo),
                max_value=int(year_hi),
                value=(int(year_lo), int(year_hi)),
                step=1,
                key="browse_filter_year_range",
            )
        )

    free_only = st.sidebar.checkbox(
        "Free games only", value=False, key="browse_filter_free"
    )
    limit_price = st.sidebar.checkbox(
        "Limit price", value=False, key="browse_filter_price_enabled"
    )
    max_price: Optional[float] = None
    if limit_price:
        max_price = float(
            st.sidebar.slider(
                "Maximum price ($)",
                min_value=0.0,
                max_value=price_upper,
                value=min(30.0, price_upper),
                step=1.0,
                key="browse_filter_max_price",
            )
        )

    st.sidebar.markdown("**Quality floors**")
    min_reviews = int(
        st.sidebar.slider(
            "Minimum total reviews",
            min_value=0,
            max_value=10000,
            value=0,
            step=100,
            key="browse_filter_min_reviews",
        )
    )
    min_bayes = float(
        st.sidebar.slider(
            "Minimum Bayes rating",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
            key="browse_filter_min_bayes",
        )
    )

    return BrowseState(
        genres=list(selected_genres),
        tags=list(selected_tags),
        platforms=list(selected_platforms),
        year_range=year_range_value,
        free_only=bool(free_only),
        max_price=max_price,
        min_reviews=min_reviews,
        min_bayes=min_bayes,
    )


# Recommendation controls (inline, per page) ----------------------------
def render_recommendation_controls(
    meta: dict, key_prefix: str
) -> tuple[Optional[str], int]:
    selectable = meta.get("selectable_models")
    if not isinstance(selectable, list) or not selectable:
        st.error("No selectable models declared in model_metadata.json.")
        return None, 10

    default_model = meta.get("selected_model")
    if default_model not in selectable:
        default_model = selectable[0]

    cols = st.columns([2, 1])
    with cols[0]:
        model_name = st.selectbox(
            "Model",
            selectable,
            index=selectable.index(default_model),
            format_func=human_model_name,
            key=f"{key_prefix}_model_name",
        )
    with cols[1]:
        top_k = meta.get("top_k")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            top_k = 20
        num_recs = st.number_input(
            "Number of recommendations",
            min_value=1,
            max_value=int(top_k),
            value=min(10, int(top_k)),
            step=1,
            key=f"{key_prefix}_num_recs",
        )
    return str(model_name), int(num_recs)


def render_refinement_filters(
    key_prefix: str, meta: dict
) -> dict[str, Any]:
    """Inline filters applied AFTER scoring. Hidden by default."""
    genres, tags, price_upper, year_bounds = load_browse_filter_data()
    year_lo, year_hi = year_bounds
    with st.expander("Refine results"):
        cols = st.columns(2)
        with cols[0]:
            sel_genres = st.multiselect(
                "Must include genres",
                genres,
                key=f"{key_prefix}_refine_genres",
            )
            sel_tags = st.multiselect(
                "Must include tags",
                tags,
                key=f"{key_prefix}_refine_tags",
            )
            sel_platforms = st.multiselect(
                "Platforms (all must be supported)",
                list(PLATFORM_COLUMNS),
                key=f"{key_prefix}_refine_platforms",
            )
            year_range: Optional[tuple[int, int]] = None
            if year_hi > year_lo:
                year_range = tuple(
                    int(v)
                    for v in st.slider(
                        "Release year",
                        min_value=int(year_lo),
                        max_value=int(year_hi),
                        value=(int(year_lo), int(year_hi)),
                        step=1,
                        key=f"{key_prefix}_refine_year_range",
                    )
                )
        with cols[1]:
            free = st.checkbox("Free only", value=False, key=f"{key_prefix}_refine_free")
            limit = st.checkbox(
                "Limit price", value=False, key=f"{key_prefix}_refine_limit_price"
            )
            max_price: Optional[float] = None
            if limit:
                max_price = float(
                    st.slider(
                        "Maximum price ($)",
                        min_value=0.0,
                        max_value=price_upper,
                        value=min(30.0, price_upper),
                        step=1.0,
                        key=f"{key_prefix}_refine_max_price",
                    )
                )
            min_reviews = int(
                st.slider(
                    "Minimum total reviews",
                    min_value=0,
                    max_value=10000,
                    value=0,
                    step=100,
                    key=f"{key_prefix}_refine_min_reviews",
                )
            )
            min_bayes = float(
                st.slider(
                    "Minimum Bayes rating",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.0,
                    step=0.05,
                    key=f"{key_prefix}_refine_min_bayes",
                )
            )
    return {
        "genres": sel_genres,
        "tags": sel_tags,
        "platforms": sel_platforms,
        "year_range": year_range,
        "free_only": free,
        "max_price": max_price,
        "min_reviews": min_reviews,
        "min_bayes": min_bayes,
    }


# Basic metric and field renderers --------------------------------------
def _render_basic_metrics(row: pd.Series, score: Optional[float] = None) -> None:
    bayes = row.get("bayes_rating")
    bayes_label = f"{float(bayes):.4f}" if _is_number(bayes) else "N/A"
    reviews = row.get("total_reviews")
    reviews_label = f"{int(reviews):,}" if _is_number(reviews) else "N/A"
    cols = st.columns(4 if score is not None else 3)
    cols[0].metric("Price", _price_label(row.get("Price")))
    cols[1].metric("Bayes rating", bayes_label)
    cols[2].metric("Total reviews", reviews_label)
    if score is not None:
        cols[3].metric("Score", f"{float(score):.4f}")


def _render_genres_tags(row: pd.Series, max_tags: int = 12) -> None:
    genres = _parse_list_cell(row.get("Genres"))
    tags = _parse_list_cell(row.get("Tags"))
    st.markdown("**Genres:** " + (", ".join(genres) if genres else "N/A"))
    st.markdown(
        "**Tags:** "
        + (", ".join(tags[:max_tags]) if tags else "N/A")
        + (" ..." if len(tags) > max_tags else "")
    )


def _render_user_rating_badge(appid: int) -> None:
    profile: UserProfile = st.session_state.get("user_profile", {})
    rating = profile.get(int(appid))
    if rating is not None:
        st.markdown(
            f"**Your rating:** {_rating_stars(float(rating))}  {float(rating):g}/10"
        )


# Rating control --------------------------------------------------------
def render_rating_control(
    appid: int, game_name: str, meta: dict, key_prefix: str
) -> None:
    """Inline 10-star rating widget with Save and Remove buttons side by side."""
    profile: UserProfile = st.session_state.setdefault("user_profile", {})
    scale = meta.get("user_rating_scale", [1.0, 10.0])
    neutral = meta.get("user_rating_neutral", 5.5)
    current = float(profile.get(int(appid), neutral))
    rating = st.select_slider(
        "Your rating",
        options=list(range(int(scale[0]), int(scale[1]) + 1)),
        value=int(round(current)),
        key=f"{key_prefix}_rating_{appid}",
    )
    st.markdown(
        f"<div style='font-size:1.4em;letter-spacing:2px'>{_rating_stars(float(rating))}"
        f" <span style='font-size:0.75em;opacity:0.75'>{rating}/10</span></div>",
        unsafe_allow_html=True,
    )
    save_col, remove_col = st.columns(2)
    if save_col.button("Save rating", key=f"{key_prefix}_save_{appid}", use_container_width=True):
        profile[int(appid)] = float(rating)
        st.success(f"Saved {rating}/10 for {game_name}.")
    if int(appid) in profile:
        if remove_col.button(
            "Remove rating",
            key=f"{key_prefix}_remove_{appid}",
            use_container_width=True,
        ):
            profile.pop(int(appid), None)
            st.rerun()


# Game profile (Browse header) ------------------------------------------
def render_game_profile(
    games: pd.DataFrame, appid: int, meta: dict
) -> Optional[pd.Series]:
    row = _lookup_appid_row(games, int(appid))
    if row is None:
        st.warning("Selected game is no longer available.")
        return None

    st.subheader("Game profile")
    with st.container(border=True):
        img_col, body_col = st.columns([1, 2])
        with img_col:
            _render_image(row.get(HEADER_IMAGE_COL))
        with body_col:
            st.markdown(f"## {row.get('Name') or 'Unknown'}")
            st.caption(
                f"AppID {row.get('AppID', 'N/A')}  ·  "
                f"Released {row.get('release_year', 'N/A')}"
            )
            _render_basic_metrics(row)
            _render_genres_tags(row, max_tags=22)
            description = row.get("description_text")
            if isinstance(description, str) and description.strip():
                with st.expander("Description"):
                    st.write(description.strip())
        st.divider()
        render_rating_control(
            int(appid), str(row.get("Name") or "this game"), meta, "profile"
        )

    screenshots = _extract_image_urls(row.get("Screenshots"))[:6]
    if screenshots:
        with st.expander("Screenshots"):
            for start in range(0, len(screenshots), 2):
                cols = st.columns(2)
                for col, url in zip(cols, screenshots[start:start + 2]):
                    with col:
                        st.image(url, use_container_width=True)
    return row


# Tile + card renderers -------------------------------------------------
def render_game_tile(
    row: pd.Series, key_prefix: str, show_user_rating: bool = False
) -> None:
    appid = int(row["AppID"])
    with st.container(border=True):
        _render_image(row.get(HEADER_IMAGE_COL))
        st.markdown(f"#### {row.get('Name') or 'Unknown'}")
        st.caption(f"AppID {appid}  ·  Released {row.get('release_year', 'N/A')}")
        if show_user_rating:
            _render_user_rating_badge(appid)
        _render_basic_metrics(row)
        genres = _parse_list_cell(row.get("Genres"))
        if genres:
            st.caption(", ".join(genres[:4]))
        if st.button(
            "Select game",
            key=f"{key_prefix}_select_{appid}",
            use_container_width=True,
        ):
            _select_game(appid)


def render_game_grid(
    rows: pd.DataFrame, key_prefix: str, show_user_rating: bool = False
) -> None:
    if rows.empty:
        st.warning("No games match the current filters.")
        return
    for start in range(0, len(rows), GRID_COLS):
        cols = st.columns(GRID_COLS)
        for col, (_, row) in zip(cols, rows.iloc[start:start + GRID_COLS].iterrows()):
            with col:
                render_game_tile(
                    row, f"{key_prefix}_{start}", show_user_rating=show_user_rating
                )


def render_recommendation_card(
    row: pd.Series,
    cand: Candidate,
    shared_genres: list[str],
    shared_tags: list[str],
    key_prefix: str,
    show_user_rating: bool = False,
) -> None:
    appid = int(row["AppID"])
    with st.container(border=True):
        _render_image(row.get(HEADER_IMAGE_COL))
        st.markdown(f"#### {row.get('Name') or 'N/A'}")
        st.caption(f"AppID {appid}  ·  Released {row.get('release_year', 'N/A')}")
        if show_user_rating:
            _render_user_rating_badge(appid)
        _render_basic_metrics(row, score=cand.score)
        _render_genres_tags(row, max_tags=10)
        st.markdown(
            "**Shared genres:** "
            + (", ".join(shared_genres) if shared_genres else "None")
        )
        st.markdown(
            "**Shared tags:** "
            + (", ".join(shared_tags[:10]) if shared_tags else "None")
        )
        st.markdown(
            f"**Name/franchise similarity:** {round(cand.name_similarity, 4):.4f}"
        )
        if st.button(
            "Select game",
            key=f"{key_prefix}_select_{appid}",
            use_container_width=True,
        ):
            _select_game(appid)


def render_recommendation_grid(
    games: pd.DataFrame,
    candidates: list[Candidate],
    source_row: Optional[pd.Series],
    profile_games: Optional[pd.DataFrame],
    key_prefix: str,
    show_user_rating: bool = False,
) -> None:
    if not candidates:
        st.warning("No recommendations match the current refinement filters.")
        return
    for start in range(0, len(candidates), GRID_COLS):
        cols = st.columns(GRID_COLS)
        for col, cand in zip(cols, candidates[start:start + GRID_COLS]):
            row = _lookup_appid_row(games, cand.appid)
            if row is None:
                continue
            if source_row is not None:
                shared_g = shared_items(source_row.get("Genres"), row.get("Genres"))
                shared_t = shared_items(source_row.get("Tags"), row.get("Tags"))
            elif profile_games is not None and not profile_games.empty:
                src_genres = ", ".join(str(v) for v in profile_games["Genres"].dropna())
                src_tags = ", ".join(str(v) for v in profile_games["Tags"].dropna())
                shared_g = shared_items(src_genres, row.get("Genres"))
                shared_t = shared_items(src_tags, row.get("Tags"))
            else:
                shared_g, shared_t = [], []
            with col:
                render_recommendation_card(
                    row,
                    cand,
                    shared_g,
                    shared_t,
                    key_prefix=f"{key_prefix}_{start}_{cand.appid}",
                    show_user_rating=show_user_rating,
                )


# Recommendation pipeline wrapper ---------------------------------------
def recommend_for_game(
    selected_appid: int,
    model_name: str,
    num_recs: int,
    meta: dict,
    games: pd.DataFrame,
) -> tuple[Optional[ModelConfig], list[Candidate]]:
    try:
        cfg = resolve_model_config(meta, model_name)
    except MetadataError as err:
        st.error(f"Model configuration error: {err}")
        return None, []

    try:
        content_matrix, content_nn, _ = load_content_nn()
        structured_matrix, structured_nn = load_structured_nn()
    except ArtifactError as err:
        st.error(f"Failed to load NN artifacts: {err}")
        return cfg, []

    source_row = _lookup_appid_row(games, selected_appid)
    source_name = str(source_row["Name"]) if source_row is not None else None
    candidate_k = int(meta.get("candidate_k", 250))
    hybrid_candidate_k = int(meta.get("hybrid_candidate_k", 100))

    # Over-fetch so refinement filters can drop candidates without emptying the grid.
    over_fetch = max(num_recs, min(50, num_recs * 3))
    try:
        content_cands = get_content_candidates(
            selected_appid, games, content_matrix, content_nn, candidate_k
        )
        structured_cands = get_structured_candidates(
            selected_appid, games, structured_matrix, structured_nn, candidate_k
        )
        ranked = score_hybrid(
            source_appid=selected_appid,
            source_name=source_name,
            content_cands=content_cands,
            structured_cands=structured_cands,
            games=games,
            cfg=cfg,
            hybrid_candidate_k=hybrid_candidate_k,
            top_n=over_fetch,
        )
        if cfg.is_reranker:
            ranked = score_reranker(
                source_appid=selected_appid,
                source_name=source_name,
                candidates=ranked,
                games=games,
                cfg=cfg,
                top_n=over_fetch,
            )
    except Exception as err:  # noqa: BLE001
        st.error(f"Recommendation pipeline failed: {err}")
        return cfg, []
    return cfg, ranked


# Pages -----------------------------------------------------------------
def render_browse_page(state: BrowseState, meta: dict, games: pd.DataFrame) -> None:
    selected_appid = st.session_state.get("source_appid")
    source_row: Optional[pd.Series] = None

    if selected_appid is not None:
        back_col, _ = st.columns([1, 4])
        with back_col:
            if st.button(
                "← Back to browsing",
                key="browse_back",
                use_container_width=True,
            ):
                _clear_selected_game()
        source_row = render_game_profile(games, int(selected_appid), meta)

    if source_row is not None:
        st.markdown("### Recommendations")
        with st.container(border=True):
            model_name, num_recs = render_recommendation_controls(meta, "browse")
            refine = render_refinement_filters("browse", meta)
            if model_name is not None:
                cfg, ranked = recommend_for_game(
                    int(selected_appid), model_name, num_recs, meta, games
                )
                ranked = apply_refinement_filters(games, ranked, **refine)[:num_recs]
                if cfg is not None and ranked:
                    st.caption(
                        f"Showing {len(ranked)} recommendations with "
                        f"**{human_model_name(cfg.model_name)}**."
                    )
                    render_recommendation_grid(
                        games,
                        ranked,
                        source_row=source_row,
                        profile_games=None,
                        key_prefix="browse_recs",
                        show_user_rating=True,
                    )
                elif cfg is not None:
                    st.warning("No recommendations match the current filters.")
        st.divider()

    st.subheader("Browse games")
    query = st.text_input("Search by game name", key="browse_search_query")
    browse_rows = apply_browse_filters(games, state, query, max_results=36)
    st.caption(f"Showing {len(browse_rows)} games.")
    render_game_grid(browse_rows, "browse_grid", show_user_rating=True)


def render_for_you_page(meta: dict, games: pd.DataFrame) -> None:
    st.subheader("For You")
    profile: UserProfile = st.session_state.get("user_profile", {})
    if not profile:
        st.info(
            "Rate some games first on the Browse page or the My Ratings page. "
            "Ratings above neutral (5.5) pull similar games up; ratings below push them down."
        )
        return

    with st.container(border=True):
        model_name, num_recs = render_recommendation_controls(meta, "for_you")
        refine = render_refinement_filters("for_you", meta)
    if model_name is None:
        return

    try:
        cfg = resolve_model_config(meta, model_name)
    except MetadataError as err:
        st.error(f"Model configuration error: {err}")
        return

    try:
        content_matrix, content_nn, _ = load_content_nn()
        structured_matrix, structured_nn = load_structured_nn()
    except ArtifactError as err:
        st.error(f"Failed to load NN artifacts: {err}")
        return

    over_fetch = max(num_recs, min(60, num_recs * 3))
    try:
        ranked = aggregate_user_profile(
            profile=profile,
            games=games,
            content_matrix=content_matrix,
            content_nn=content_nn,
            structured_matrix=structured_matrix,
            structured_nn=structured_nn,
            cfg=cfg,
            candidate_k=int(meta.get("candidate_k", 250)),
            hybrid_candidate_k=int(meta.get("hybrid_candidate_k", 100)),
            user_rating_neutral=float(meta.get("user_rating_neutral", 5.5)),
            top_n=over_fetch,
        )
    except Exception as err:  # noqa: BLE001
        st.error(f"For-You pipeline failed: {err}")
        return

    ranked = apply_refinement_filters(games, ranked, **refine)[:num_recs]

    if not ranked:
        st.warning("No recommendations match the current refinement filters.")
        return

    st.caption(
        f"Showing {len(ranked)} recommendations from {len(profile)} rated games "
        f"with **{human_model_name(cfg.model_name)}**."
    )
    profile_games = games[games["AppID"].isin(list(profile.keys()))]
    render_recommendation_grid(
        games,
        ranked,
        source_row=None,
        profile_games=profile_games,
        key_prefix="for_you_recs",
        show_user_rating=True,
    )


def render_my_ratings_page(games: pd.DataFrame, meta: dict) -> None:
    st.subheader("My Ratings")
    profile: UserProfile = st.session_state.setdefault("user_profile", {})
    scale = meta.get("user_rating_scale", [1.0, 10.0])
    neutral = meta.get("user_rating_neutral", 5.5)

    with st.expander("Rate a new game", expanded=not profile):
        query = st.text_input("Search by game name", key="rating_search_query")
        options = build_selector_options(games, query)
        if query and not options:
            st.warning("No games match the current search text.")
        elif options:
            labels = [label for label, _ in options]
            selected_label = st.selectbox(
                "Pick a game", labels, key="rating_selected_label"
            )
            selected_appid = dict(options)[selected_label]
            current = float(profile.get(int(selected_appid), neutral))
            rating = st.select_slider(
                "Your rating",
                options=list(range(int(scale[0]), int(scale[1]) + 1)),
                value=int(round(current)),
                key="rating_new_value",
            )
            st.markdown(
                f"<div style='font-size:1.4em;letter-spacing:2px'>"
                f"{_rating_stars(float(rating))} "
                f"<span style='font-size:0.75em;opacity:0.75'>{rating}/10</span></div>",
                unsafe_allow_html=True,
            )
            if st.button(
                "Save rating", key="rating_save_new", use_container_width=True
            ):
                profile[int(selected_appid)] = float(rating)
                st.success(f"Saved {rating}/10 for {selected_label}.")

    if not profile:
        st.info("No games rated yet. Add one above to build your profile.")
        return

    rated_rows = games[games["AppID"].isin(list(profile.keys()))].copy()
    order = {appid: i for i, appid in enumerate(profile.keys())}
    rated_rows["_rating_order"] = rated_rows["AppID"].map(order)
    rated_rows = rated_rows.sort_values("_rating_order")

    for start in range(0, len(rated_rows), GRID_COLS):
        cols = st.columns(GRID_COLS)
        for col, (_, row) in zip(cols, rated_rows.iloc[start:start + GRID_COLS].iterrows()):
            appid = int(row["AppID"])
            with col:
                with st.container(border=True):
                    _render_image(row.get(HEADER_IMAGE_COL))
                    st.markdown(f"#### {row.get('Name') or 'Unknown'}")
                    st.caption(
                        f"AppID {appid}  ·  Released {row.get('release_year', 'N/A')}"
                    )
                    rating = profile.get(appid)
                    if rating is not None:
                        st.markdown(
                            f"**Your rating:** {_rating_stars(float(rating))} {rating:g}/10"
                        )
                    _render_basic_metrics(row)
                    action_cols = st.columns(2)
                    if action_cols[0].button(
                        "Select game",
                        key=f"my_rating_open_{appid}",
                        use_container_width=True,
                    ):
                        _select_game(appid)
                    if action_cols[1].button(
                        "Remove rating",
                        key=f"my_rating_remove_{appid}",
                        use_container_width=True,
                    ):
                        profile.pop(appid, None)
                        st.rerun()


def render_leaderboards() -> None:
    """Display both leaderboard CSVs with graceful fallback."""
    st.subheader("Model leaderboards")
    try:
        boards = load_leaderboards()
    except ArtifactError as err:
        st.error(f"Leaderboard load failed: {err}")
        return

    primary = boards.get("model_leaderboard")
    selectable = boards.get("selectable_model_leaderboard")

    st.markdown("**`model_leaderboard.csv`**")
    if primary is None:
        st.warning("`model_leaderboard.csv` is missing or unreadable.")
    else:
        st.dataframe(primary, hide_index=True, use_container_width=True)

    st.markdown("**`selectable_model_leaderboard.csv`**")
    if selectable is None:
        st.warning("`selectable_model_leaderboard.csv` is missing or unreadable.")
    else:
        st.dataframe(selectable, hide_index=True, use_container_width=True)


# ======================================================================
# Section 7: main() entry point
# ======================================================================
def main() -> None:
    """Top-level entry point.

    Owns global page state:
      * ``active_page`` — which page is currently rendered
      * ``pending_page`` — set by deep links (e.g. a "Select game" button from
        a recommendation card) so the next render jumps to the Browse page
      * Browse-only session state is cleared on every page transition so the
        Browse page always opens fresh (no stale game profile, search, or
        filters from a previous visit).
    """
    st.set_page_config(
        page_title="Steam Recommender",
        page_icon="🎮",
        layout="wide",
    )

    try:
        meta = load_metadata()
    except ArtifactError as err:
        st.error(f"Failed to load model_metadata.json: {err}")
        return

    try:
        games = load_games_table()
    except ArtifactError as err:
        st.error(f"Failed to load games_app_table.parquet: {err}")
        return

    # Page routing -----------------------------------------------------
    page_names = ("Browse", "For You", "My Ratings", "Leaderboards")
    previous_page = st.session_state.get("active_page", "Browse")
    pending_page = st.session_state.pop("pending_page", None)
    if pending_page in page_names:
        # Deep links always win (e.g. "Select game" on a recommendation card
        # jumps to Browse regardless of which page the user was viewing).
        st.session_state["active_page"] = pending_page
    elif "active_page" not in st.session_state:
        st.session_state["active_page"] = "Browse"

    # Brand + page picker live at the top of the sidebar.
    st.sidebar.title("🎮 Steam Recommender")
    st.sidebar.markdown("##### Navigation")
    page = st.sidebar.radio(
        "Page",
        page_names,
        label_visibility="collapsed",
        key="active_page",
    )

    # Browse reset: if the user navigates away from Browse and later returns,
    # clear the source game, search, and filter state so Browse always opens
    # fresh (per user request).
    if previous_page != "Browse" and page == "Browse" and pending_page is None:
        _reset_browse_state()

    # Browse filters live in the sidebar, but only when viewing Browse.
    browse_state: Optional[BrowseState] = None
    if page == "Browse":
        browse_state = render_browse_sidebar(games)

    st.sidebar.divider()
    st.sidebar.caption(
        "Tip: click **Select game** on any card to jump to its profile."
    )

    # Dispatch ---------------------------------------------------------
    try:
        if page == "Browse":
            assert browse_state is not None  # for type checkers
            render_browse_page(browse_state, meta, games)
        elif page == "For You":
            render_for_you_page(meta, games)
        elif page == "My Ratings":
            render_my_ratings_page(games, meta)
        else:
            render_leaderboards()
    except Exception as err:  # noqa: BLE001
        st.error(f"Unexpected error on {page} page: {err}")


if __name__ == "__main__":
    main()
