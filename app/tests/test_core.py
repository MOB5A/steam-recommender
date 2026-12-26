"""Tests for the numpy-only recommender core against an independent reference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from desktop.core import Filters, RecommenderCore, normalize_name_tokens, token_jaccard

FORZA_APPID = 1551360
CSGO_APPID = 730
STARDEW_APPID = 413150


def _sample_appid(core: RecommenderCore, preferred: int) -> int:
    if core.row_for_appid(preferred) is not None:
        return preferred
    return int(core.appid_col[0])


def _load_csr(path: Path):
    from scipy import sparse

    with np.load(path) as payload:
        matrix = sparse.csr_matrix(
            (payload["data"], payload["indices"], payload["indptr"]),
            shape=tuple(int(x) for x in payload["shape"]),
        )
    return matrix.astype(np.float32)


def _normalized_rows(matrix):
    from sklearn.preprocessing import normalize

    return normalize(matrix, norm="l2", copy=True)


def _reference_top_neighbors(matrix, appids: np.ndarray, row_id: int, k: int):
    """Top-k cosine neighbours computed with scipy sparse dot products."""
    sims = np.asarray((matrix @ matrix[row_id].T).toarray()).ravel()
    sims[row_id] = -np.inf
    sims = np.clip(sims, 0.0, 1.0)
    order = np.lexsort((appids, -sims))
    top = order[:k]
    return appids[top], sims[top]


def test_recommend_for_game_returns_sorted_unique_recs(core: RecommenderCore) -> None:
    appid = _sample_appid(core, FORZA_APPID)
    recs = core.recommend_for_game(appid, "09_hybrid_quality", 10)
    assert len(recs) == 10
    returned = [rec.appid for rec in recs]
    assert len(set(returned)) == len(returned)
    assert appid not in returned
    scores = [rec.score for rec in recs]
    assert scores == sorted(scores, reverse=True)
    for rec in recs:
        assert rec.name
        assert rec.header_image.startswith("http")
        assert 0.0 <= rec.bayes_rating <= 1.0
        assert rec.total_reviews >= 0


def test_cosine_neighbors_match_scipy_and_sklearn(core: RecommenderCore, artifacts_dir: Path) -> None:
    from sklearn.neighbors import NearestNeighbors

    matrix_path = artifacts_dir / f"{core.meta['best_content_model']}_feature_matrix.npz"
    csr = _load_csr(matrix_path)
    normalized = _normalized_rows(csr)
    appids = core.appid_col

    sample_rows = [0, len(appids) // 3, len(appids) // 2, len(appids) - 1]
    for preferred in (FORZA_APPID, STARDEW_APPID, CSGO_APPID):
        row_id = core.row_for_appid(preferred)
        if row_id is not None:
            sample_rows.append(row_id)

    for row_id in sample_rows:
        core_rows, core_sims = core._top_neighbors(core.content_matrix, row_id, 20)
        ref_appids, ref_sims = _reference_top_neighbors(normalized, appids, row_id, 20)
        assert list(appids[core_rows]) == list(ref_appids)
        np.testing.assert_allclose(core_sims, ref_sims, atol=1e-4)

    nn = NearestNeighbors(n_neighbors=21, metric="cosine", algorithm="brute")
    nn.fit(normalized)
    for row_id in sample_rows[:3]:
        distances, indices = nn.kneighbors(normalized[row_id], n_neighbors=21)
        neighbors = [int(idx) for idx in indices[0] if int(idx) != row_id][:20]
        core_rows, _ = core._top_neighbors(core.content_matrix, row_id, 20)
        assert set(appids[neighbors]) == set(appids[core_rows])


def test_hybrid_scores_match_reference(core: RecommenderCore, artifacts_dir: Path) -> None:
    appid = _sample_appid(core, FORZA_APPID)
    row_id = core.row_for_appid(appid)
    model_name = "09_hybrid_quality"
    cfg = core.models[model_name]

    content = _normalized_rows(_load_csr(artifacts_dir / f"{core.meta['best_content_model']}_feature_matrix.npz"))
    structured = _normalized_rows(_load_csr(artifacts_dir / f"{core.meta['structured_model']}_feature_matrix.npz"))

    def top_k(matrix, k):
        sims = np.asarray((matrix @ matrix[row_id].T).toarray()).ravel()
        sims[row_id] = -np.inf
        sims = np.clip(sims, 0.0, 1.0)
        order = np.lexsort((core.appid_col, -sims))
        return [(int(core.appid_col[i]), float(sims[i])) for i in order[:k]]

    merged: dict[int, dict[str, float]] = {}
    for source, key in ((top_k(content, core.candidate_k), "content_sim"), (top_k(structured, core.candidate_k), "structured_sim")):
        for cand_appid, sim in source:
            entry = merged.setdefault(cand_appid, {"content_sim": 0.0, "structured_sim": 0.0})
            entry[key] = max(entry[key], sim)
    limited = list(merged.items())[: core.hybrid_candidate_k]

    quality = core.quality_columns[cfg.quality_col]
    source_tokens = normalize_name_tokens(core.name_col[row_id])
    expected = []
    for cand_appid, sims in limited:
        cand_row = core.appid_to_row.get(cand_appid)
        if cand_row is None or cand_appid == appid:
            continue
        score = (
            cfg.weights.get("content", 0.0) * sims["content_sim"]
            + cfg.weights.get("structured", 0.0) * sims["structured_sim"]
            + cfg.weights.get("quality", 0.0) * float(quality[cand_row])
            + cfg.weights.get("review_conf", 0.0) * float(core.review_conf_col[cand_row])
            + cfg.weights.get("name", 0.0) * token_jaccard(source_tokens, core.name_tokens[cand_row])
        )
        expected.append((cand_appid, score))
    expected.sort(key=lambda item: (-item[1], item[0]))
    expected = expected[:20]

    recs = core.recommend_for_game(appid, model_name, 20)
    assert [rec.appid for rec in recs] == [cand_appid for cand_appid, _ in expected]
    np.testing.assert_allclose([rec.score for rec in recs], [score for _, score in expected], atol=1e-5)


def test_all_selectable_models_return_results(core: RecommenderCore) -> None:
    appid = _sample_appid(core, FORZA_APPID)
    assert core.selectable_models
    for model_name in core.selectable_models:
        recs = core.recommend_for_game(appid, model_name, 5)
        assert recs, f"no recommendations for {model_name}"
        scores = [rec.score for rec in recs]
        assert scores == sorted(scores, reverse=True)


def test_quality_signal_matches_model_column(core: RecommenderCore) -> None:
    appid = _sample_appid(core, FORZA_APPID)
    for model_name in core.selectable_models:
        cfg = core.models[model_name]
        quality = core.quality_columns[cfg.quality_col]
        for rec in core.recommend_for_game(appid, model_name, 5):
            row_id = core.row_for_appid(rec.appid)
            assert rec.quality_signal == pytest.approx(float(quality[row_id]), abs=1e-6)


def test_profile_recommendations(core: RecommenderCore) -> None:
    ratings = {}
    for preferred, rating in ((FORZA_APPID, 10.0), (CSGO_APPID, 2.0), (STARDEW_APPID, 9.0)):
        if core.row_for_appid(preferred) is not None:
            ratings[preferred] = rating
    assert ratings
    recs = core.recommend_for_profile(ratings, "09_hybrid_quality", 10)
    assert recs
    assert not set(ratings).intersection(rec.appid for rec in recs)
    scores = [rec.score for rec in recs]
    assert scores == sorted(scores, reverse=True)

    neutral = {next(iter(ratings)): core.user_rating_neutral}
    assert core.recommend_for_profile(neutral, "09_hybrid_quality", 10) == []
    assert core.recommend_for_profile({}, "09_hybrid_quality", 10) == []


def test_filters_are_applied(core: RecommenderCore) -> None:
    appid = _sample_appid(core, FORZA_APPID)
    model = "09_hybrid_quality"

    free = core.recommend_for_game(appid, model, 20, Filters(free_only=True))
    assert all(rec.price == 0.0 for rec in free)

    strict = core.recommend_for_game(appid, model, 20, Filters(min_reviews=1000, min_bayes=0.8))
    assert all(rec.total_reviews >= 1000 and rec.bayes_rating >= 0.8 for rec in strict)

    action = core.recommend_for_game(appid, model, 20, Filters(genres=["Action"]))
    assert all("Action" in rec.genres for rec in action)

    linux = core.recommend_for_game(appid, model, 20, Filters(platforms=["Linux"]))
    assert all(core.linux_col[core.row_for_appid(rec.appid)] for rec in linux)

    cheap = core.recommend_for_game(appid, model, 20, Filters(max_price=10.0))
    assert all(rec.price <= 10.0 for rec in cheap)


def test_search_games_and_count(core: RecommenderCore) -> None:
    results = core.search_games("forza", limit=50)
    assert results
    for appid in results:
        row_id = core.row_for_appid(appid)
        assert "forza" in core.name_col[row_id].lower()
    assert core.count_matching("forza") == len(core.search_games("forza", limit=10_000_000))
    assert len(core.search_games("forza", limit=2)) == 2

    racing_free = core.search_games("", Filters(genres=["Racing"], free_only=True), limit=100)
    assert racing_free
    for appid in racing_free:
        row_id = core.row_for_appid(appid)
        assert "Racing" in core.genre_lists[row_id]
        assert core.price_col[row_id] == 0.0


def test_game_summary_matches_table(core: RecommenderCore) -> None:
    appid = _sample_appid(core, FORZA_APPID)
    summary = core.game_summary(appid)
    assert summary is not None
    assert summary.appid == appid
    assert len(summary.screenshots) <= 6
    assert len(summary.description) <= 503
    assert summary.name == core.name_col[core.row_for_appid(appid)]


def test_unknown_appid_and_model(core: RecommenderCore) -> None:
    appid = _sample_appid(core, FORZA_APPID)
    assert core.recommend_for_game(999_999_999) == []
    assert core.game_summary(999_999_999) is None
    with pytest.raises(ValueError):
        core.recommend_for_game(appid, "does_not_exist")


def test_metadata_has_ir_metrics_and_split(core: RecommenderCore) -> None:
    meta = json.loads((core.artifacts_dir / "model_metadata.json").read_text(encoding="utf-8"))
    assert "ir_metrics" in meta
    assert meta["ir_metrics"]["relevance_min_shared_tags"] >= 1
    assert 0.0 < meta["ir_metrics"]["relevance_min_tag_jaccard"] <= 1.0
    assert meta["reranker_split"] == {"train": 0.70, "validation": 0.15, "test": 0.15}


def test_smoke_test_cli(artifacts_dir: Path, capsys) -> None:
    from desktop.main import main

    exit_code = main(["--artifacts", str(artifacts_dir), "--smoke-test"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "smoke-test ok" in captured.out
