"""Entry point for the Steam Recommender desktop application."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

from .core import RecommenderCore


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Steam Recommender desktop application")
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=None,
        help="Folder with model artifacts and games_app_table (defaults to the app folder or the bundled artifacts).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Load artifacts, run a sample recommendation and exit without opening a window.",
    )
    parser.add_argument(
        "--screenshots",
        type=Path,
        default=None,
        help="Render the main pages to image files in this folder and exit.",
    )
    return parser.parse_args(argv)


def _log(message: str) -> None:
    if sys.stdout is not None:
        print(message, flush=True)


def _wait(app, milliseconds: int) -> None:
    from .widgets import ImageCache

    end = time.time() + milliseconds / 1000.0
    while time.time() < end:
        app.processEvents()
        time.sleep(0.02)
    cache = ImageCache.instance()
    deadline = time.time() + 10.0
    while cache.pending_count() and time.time() < deadline:
        app.processEvents()
        time.sleep(0.02)
    app.processEvents()


def _find_appid(core: RecommenderCore, name: str, fallback: Optional[int] = None) -> Optional[int]:
    matches = core.games.index[core.games["Name"] == name]
    if len(matches):
        return int(core.games.loc[matches[0], "AppID"])
    return fallback


def render_screenshots(app, window, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    window.resize(1440, 900)
    window.show()
    _wait(app, 2500)

    window._switch_page(0)
    window.browse_page.clear_selection()
    _wait(app, 2500)
    window.grab().save(str(out_dir / "MainMenu.jpg"), "JPG", 92)

    window.browse_page.search_input.setText("forza")
    _wait(app, 2500)
    window.grab().save(str(out_dir / "Searching.png"))

    appid = _find_appid(window.core, "Forza Horizon 5", fallback=1551360)
    window.browse_page.search_input.setText("")
    if appid is not None:
        window.browse_page.select_game(appid)
    _wait(app, 3000)
    window.grab().save(str(out_dir / "GameProfileandRating.png"))

    window.browse_page.rec_controls.filters_button.setChecked(True)
    window.browse_page.scroll_to_recommendations()
    _wait(app, 2500)
    window.grab().save(str(out_dir / "RecommendationModels.png"))

    ratings: dict[int, float] = {}
    if appid is not None:
        ratings[appid] = 10.0
    csgo = _find_appid(window.core, "Counter-Strike: Global Offensive", fallback=730)
    stardew = _find_appid(window.core, "Stardew Valley", fallback=413150)
    if csgo is not None:
        ratings[csgo] = 2.0
    if stardew is not None:
        ratings[stardew] = 9.0
    window.ratings = ratings
    window.browse_page.set_ratings(ratings)
    window._switch_page(1)
    _wait(app, 3000)
    window.grab().save(str(out_dir / "ForYouPage.png"))

    window._switch_page(2)
    _wait(app, 2000)
    window.grab().save(str(out_dir / "MyRatingsPage.png"))
    _log(f"Screenshots saved to {out_dir}")


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(list(sys.argv[1:] if argv is None else argv))

    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from .main_window import MainWindow
    from .theme import body_font, brand_mark, build_stylesheet, load_fonts

    core = RecommenderCore(args.artifacts)

    if args.smoke_test:
        sample_appid = _find_appid(core, "Forza Horizon 5")
        if sample_appid is None:
            sample_appid = int(core.appid_col[0])
        recs = core.recommend_for_game(sample_appid, core.selected_model, 10)
        assert recs, "no recommendations returned"
        profile_recs = core.recommend_for_profile({sample_appid: 10.0}, core.selected_model, 5)
        assert profile_recs, "no profile recommendations returned"
        _log(
            f"smoke-test ok: games={len(core.games)} model={core.selected_model} "
            f"query={sample_appid} recs={len(recs)} top={recs[0].name!r} score={recs[0].score:.4f} "
            f"profile_recs={len(profile_recs)}"
        )
        return 0

    app = QApplication(sys.argv[:1])
    load_fonts()
    app.setApplicationName("Steam Recommender")
    app.setWindowIcon(QIcon(brand_mark(64)))
    app.setStyleSheet(build_stylesheet())
    app.setFont(body_font(10))
    window = MainWindow(core)
    window.show()
    if args.screenshots is not None:
        render_screenshots(app, window, args.screenshots)
        return 0
    return app.exec()
