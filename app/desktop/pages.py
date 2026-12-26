"""Pages of the Steam Recommender desktop application."""

from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .core import Filters, GameSummary, Recommendation, RecommenderCore
from .theme import PALETTE, body_font, display_font, icon
from .widgets import (
    Banner,
    EmptyState,
    FlowLayout,
    ImageLabel,
    Pill,
    PriceInput,
    Stat,
    RatingControl,
    StarRating,
    format_reviews,
    price_label,
)


def _clear_layout(layout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        if widget is not None:
            widget.hide()
            widget.setParent(None)
            widget.deleteLater()
        elif item.layout() is not None:
            _clear_layout(item.layout())
    parent = layout.parentWidget()
    if parent is not None:
        for child in parent.findChildren(QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly):
            child.hide()
            child.setParent(None)
            child.deleteLater()


def _elide(text: str, limit: int) -> str:
    text = str(text)
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _pill_flow(caption: str, items: list[str], tone: str = "neutral") -> QWidget:
    holder = QWidget()
    flow = FlowLayout(holder, spacing=6)
    caption_label = QLabel(caption)
    caption_label.setObjectName("Faint")
    flow.addWidget(caption_label)
    for item in items:
        flow.addWidget(Pill(item, tone))
    return holder


class PageHeader(QWidget):
    def __init__(self, title: str, subtitle: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        title_label = QLabel(title.upper())
        title_label.setObjectName("PageTitle")
        subtitle_label = QLabel(subtitle)
        subtitle_label.setObjectName("PageSubtitle")
        subtitle_label.setWordWrap(True)
        layout.addWidget(title_label)
        layout.addWidget(subtitle_label)


class GameCard(QFrame):
    selectRequested = Signal(int)

    def __init__(
        self,
        core: RecommenderCore,
        appid: int,
        rating: Optional[float] = None,
        recommendation: Optional[Recommendation] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setFixedWidth(320)
        self.appid = int(appid)
        summary = core.game_summary(appid)
        if summary is None:
            return
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        image = ImageLabel(296, 138)
        image.set_url(summary.header_image)
        layout.addWidget(image)
        if recommendation is not None:
            badge = QLabel(f"{recommendation.score:.3f}", image)
            badge.setObjectName("ScoreBadge")
            badge.setToolTip("Recommendation score")
            badge.adjustSize()
            badge.move(image.width() - badge.width() - 8, 8)
            badge.raise_()

        title = QLabel(_elide(summary.name, 44))
        title.setObjectName("CardTitle")
        title.setWordWrap(True)
        title.setFixedHeight(46)
        title.setToolTip(summary.name)
        layout.addWidget(title)

        meta = QLabel(f"{summary.release_year}  ·  {price_label(summary.price)}  ·  {', '.join(summary.genres[:3]) or 'No genres'}")
        meta.setObjectName("CardMeta")
        meta.setWordWrap(True)
        meta.setFixedHeight(32)
        layout.addWidget(meta)

        stats = QHBoxLayout()
        stats.setSpacing(6)
        bayes = QLabel(f"Bayes {summary.bayes_rating:.3f}")
        bayes.setObjectName("CardStat")
        reviews = QLabel(f"·  {format_reviews(summary.total_reviews)} reviews")
        reviews.setObjectName("CardMeta")
        stats.addWidget(bayes)
        stats.addWidget(reviews)
        stats.addStretch(1)
        layout.addLayout(stats)

        if recommendation is not None and recommendation.shared_tags:
            shared = QLabel("Shared tags: " + ", ".join(recommendation.shared_tags[:4]))
            shared.setObjectName("CardBody")
            shared.setWordWrap(True)
            shared.setFixedHeight(34)
            layout.addWidget(shared)
        elif recommendation is not None and recommendation.shared_genres:
            shared = QLabel("Shared genres: " + ", ".join(recommendation.shared_genres[:4]))
            shared.setObjectName("CardBody")
            shared.setWordWrap(True)
            shared.setFixedHeight(34)
            layout.addWidget(shared)

        footer = QHBoxLayout()
        footer.setSpacing(8)
        if rating is not None:
            footer.addWidget(Pill(f"Your rating {rating:g}/10", "accent"))
        footer.addStretch(1)
        select_button = QPushButton("Select game")
        select_button.setObjectName("LinkButton")
        select_button.setCursor(Qt.CursorShape.PointingHandCursor)
        select_button.clicked.connect(lambda: self.selectRequested.emit(self.appid))
        footer.addWidget(select_button)
        layout.addLayout(footer)
        layout.addStretch(1)


class RecommendationControls(QWidget):
    changed = Signal()

    def __init__(self, core: RecommenderCore, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.core = core
        self._filters_visible = False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(10)

        row = QHBoxLayout()
        row.setSpacing(10)
        model_label = QLabel("Model")
        model_label.setObjectName("Muted")
        self.model_combo = QComboBox()
        for model_name in core.selectable_models:
            self.model_combo.addItem(core.display_name(model_name), model_name)
        default_index = self.model_combo.findData(core.selected_model)
        if default_index >= 0:
            self.model_combo.setCurrentIndex(default_index)
        self.model_combo.setMinimumWidth(220)
        self.model_combo.currentIndexChanged.connect(lambda _: self.changed.emit())

        count_label = QLabel("Recommendations")
        count_label.setObjectName("Muted")
        self.count_spin = QSpinBox()
        self.count_spin.setRange(5, 50)
        self.count_spin.setValue(core.top_k)
        self.count_spin.setSingleStep(5)
        self.count_spin.setFixedWidth(80)
        self.count_spin.valueChanged.connect(lambda _: self.changed.emit())

        self.filters_button = QPushButton("Filters")
        self.filters_button.setObjectName("SecondaryButton")
        self.filters_button.setIcon(icon("filter", PALETTE["text_muted"], 16))
        self.filters_button.setCheckable(True)
        self.filters_button.toggled.connect(self._toggle_filters)

        row.addWidget(model_label)
        row.addWidget(self.model_combo)
        row.addSpacing(8)
        row.addWidget(count_label)
        row.addWidget(self.count_spin)
        row.addStretch(1)
        row.addWidget(self.filters_button)
        outer.addLayout(row)

        self.filters_panel = QFrame()
        self.filters_panel.setObjectName("Panel")
        self.filters_panel.setVisible(False)
        grid = QGridLayout(self.filters_panel)
        grid.setContentsMargins(14, 12, 14, 12)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(8)

        self.min_reviews_spin = QSpinBox()
        self.min_reviews_spin.setRange(0, 1_000_000)
        self.min_reviews_spin.setSingleStep(50)
        self.min_reviews_spin.setValue(0)
        self.min_reviews_spin.valueChanged.connect(lambda _: self.changed.emit())

        self.min_bayes_spin = QDoubleSpinBox()
        self.min_bayes_spin.setRange(0.0, 1.0)
        self.min_bayes_spin.setSingleStep(0.05)
        self.min_bayes_spin.setDecimals(2)
        self.min_bayes_spin.setValue(0.0)
        self.min_bayes_spin.valueChanged.connect(lambda _: self.changed.emit())

        self.max_price_input = PriceInput()
        self.max_price_input.valueChanged.connect(lambda: self.changed.emit())

        self.free_only_check = QCheckBox("Free only")
        self.free_only_check.toggled.connect(lambda _: self.changed.emit())

        self.platform_checks: dict[str, QCheckBox] = {}
        platform_box = QHBoxLayout()
        for platform in ("Windows", "Mac", "Linux"):
            check = QCheckBox(platform)
            check.toggled.connect(lambda _: self.changed.emit())
            self.platform_checks[platform] = check
            platform_box.addWidget(check)

        grid.addWidget(QLabel("Min reviews"), 0, 0)
        grid.addWidget(self.min_reviews_spin, 0, 1)
        grid.addWidget(QLabel("Min Bayes rating"), 0, 2)
        grid.addWidget(self.min_bayes_spin, 0, 3)
        grid.addWidget(QLabel("Max price ($)"), 0, 4)
        grid.addWidget(self.max_price_input, 0, 5)
        grid.addWidget(self.free_only_check, 1, 0)
        grid.addWidget(QLabel("Platforms"), 1, 2)
        grid.addLayout(platform_box, 1, 3, 1, 3)
        outer.addWidget(self.filters_panel)

    def _toggle_filters(self, checked: bool) -> None:
        self.filters_panel.setVisible(checked)

    def model_name(self) -> str:
        return str(self.model_combo.currentData())

    def num_recs(self) -> int:
        return int(self.count_spin.value())

    def filters(self) -> Filters:
        platforms = [name for name, check in self.platform_checks.items() if check.isChecked()]
        max_price = self.max_price_input.value() or None
        return Filters(
            platforms=platforms,
            free_only=self.free_only_check.isChecked(),
            max_price=max_price,
            min_reviews=int(self.min_reviews_spin.value()),
            min_bayes=float(self.min_bayes_spin.value()),
        )


class BrowsePage(QWidget):
    def __init__(self, core: RecommenderCore, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.core = core
        self.ratings: dict[int, float] = {}
        self.selected_appid: Optional[int] = None
        self._browse_limit = 36
        self._browse_query = ""
        self._browse_genre = ""
        self._browse_tag = ""
        self._browse_platform = ""
        self._browse_free_only = False
        self._browse_min_reviews = 0
        self._browse_min_bayes = 0.0
        self._browse_max_price = 0.0

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        self.layout_main = QVBoxLayout(content)
        self.layout_main.setContentsMargins(32, 26, 32, 32)
        self.layout_main.setSpacing(16)
        self.scroll.setWidget(content)
        root.addWidget(self.scroll)

        self.header = PageHeader(
            "Browse games",
            "Search 92,423 Steam games, open a game profile and get top recommendations from five models.",
        )
        self.layout_main.addWidget(self.header)
        self.banner = Banner()
        self.layout_main.addWidget(self.banner)

        self.profile_container = QWidget()
        self.profile_layout = QVBoxLayout(self.profile_container)
        self.profile_layout.setContentsMargins(0, 0, 0, 0)
        self.profile_layout.setSpacing(16)
        self.profile_container.setVisible(False)
        self.layout_main.addWidget(self.profile_container)

        self.browse_container = QWidget()
        self.browse_layout = QVBoxLayout(self.browse_container)
        self.browse_layout.setContentsMargins(0, 0, 0, 0)
        self.browse_layout.setSpacing(12)
        self.layout_main.addWidget(self.browse_container)

        self._build_browse_controls()
        self.results_label = QLabel("")
        self.results_label.setObjectName("Muted")
        self.browse_layout.addWidget(self.results_label)
        self.grid_container = QWidget()
        self.grid_layout = FlowLayout(self.grid_container, spacing=16)
        self.browse_layout.addWidget(self.grid_container)
        self.more_button = QPushButton("Show more")
        self.more_button.setObjectName("SecondaryButton")
        self.more_button.clicked.connect(self._show_more)
        self.browse_layout.addWidget(self.more_button, alignment=Qt.AlignmentFlag.AlignCenter)
        self.browse_layout.addStretch(1)

        self._refresh_browse()

    def _build_browse_controls(self) -> None:
        panel = QFrame()
        panel.setObjectName("Panel")
        panel.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        row1 = QHBoxLayout()
        row1.setSpacing(10)
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Search by game name…")
        self.search_input.setClearButtonEnabled(True)
        self.search_input.addAction(icon("search", PALETTE["text_faint"], 16), QLineEdit.ActionPosition.LeadingPosition)
        self.search_input.setMinimumWidth(240)
        self.search_input.setMaximumWidth(460)
        self.search_input.textChanged.connect(self._on_search_changed)
        row1.addWidget(self.search_input, 2)

        self.genre_combo = QComboBox()
        self.genre_combo.addItem("All genres", "")
        for genre in self.core.filter_options["genres"]:
            self.genre_combo.addItem(genre, genre)
        self.genre_combo.currentIndexChanged.connect(self._on_filter_changed)
        row1.addWidget(self.genre_combo, 1)

        self.tag_combo = QComboBox()
        self.tag_combo.addItem("All tags", "")
        for tag in self.core.filter_options["tags"]:
            self.tag_combo.addItem(tag, tag)
        self.tag_combo.currentIndexChanged.connect(self._on_filter_changed)
        row1.addWidget(self.tag_combo, 1)

        self.platform_combo = QComboBox()
        self.platform_combo.addItem("All platforms", "")
        for platform in ("Windows", "Mac", "Linux"):
            self.platform_combo.addItem(platform, platform)
        self.platform_combo.currentIndexChanged.connect(self._on_filter_changed)
        row1.addWidget(self.platform_combo, 1)
        for combo in (self.genre_combo, self.tag_combo, self.platform_combo):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(10)
            combo.setMaximumWidth(200)
        layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(14)
        self.free_check = QCheckBox("Free only")
        self.free_check.toggled.connect(self._on_filter_changed)
        row2.addWidget(self.free_check)

        row2.addWidget(QLabel("Min reviews"))
        self.min_reviews_spin = QSpinBox()
        self.min_reviews_spin.setRange(0, 1_000_000)
        self.min_reviews_spin.setSingleStep(100)
        self.min_reviews_spin.setFixedWidth(100)
        self.min_reviews_spin.valueChanged.connect(self._on_filter_changed)
        row2.addWidget(self.min_reviews_spin)

        row2.addWidget(QLabel("Min Bayes"))
        self.min_bayes_spin = QDoubleSpinBox()
        self.min_bayes_spin.setRange(0.0, 1.0)
        self.min_bayes_spin.setSingleStep(0.05)
        self.min_bayes_spin.setDecimals(2)
        self.min_bayes_spin.setFixedWidth(80)
        self.min_bayes_spin.valueChanged.connect(self._on_filter_changed)
        row2.addWidget(self.min_bayes_spin)

        row2.addWidget(QLabel("Max price ($)"))
        self.max_price_input = PriceInput()
        self.max_price_input.valueChanged.connect(self._on_filter_changed)
        row2.addWidget(self.max_price_input)

        reset_button = QPushButton("Reset filters")
        reset_button.setObjectName("GhostButton")
        reset_button.clicked.connect(self._reset_filters)
        row2.addStretch(1)
        row2.addWidget(reset_button)
        layout.addLayout(row2)

        self.browse_layout.addWidget(panel)

    def _on_search_changed(self, text: str) -> None:
        self._browse_query = text
        self._browse_limit = 36
        self._refresh_browse()

    def _on_filter_changed(self, *args) -> None:
        self._browse_genre = str(self.genre_combo.currentData() or "")
        self._browse_tag = str(self.tag_combo.currentData() or "")
        self._browse_platform = str(self.platform_combo.currentData() or "")
        self._browse_free_only = self.free_check.isChecked()
        self._browse_min_reviews = int(self.min_reviews_spin.value())
        self._browse_min_bayes = float(self.min_bayes_spin.value())
        self._browse_max_price = float(self.max_price_input.value())
        self._browse_limit = 36
        self._refresh_browse()

    def _reset_filters(self) -> None:
        self.search_input.blockSignals(True)
        self.search_input.clear()
        self.search_input.blockSignals(False)
        for combo in (self.genre_combo, self.tag_combo, self.platform_combo):
            combo.blockSignals(True)
            combo.setCurrentIndex(0)
            combo.blockSignals(False)
        for widget in (self.free_check, self.min_reviews_spin, self.min_bayes_spin, self.max_price_input):
            widget.blockSignals(True)
        self.free_check.setChecked(False)
        self.min_reviews_spin.setValue(0)
        self.min_bayes_spin.setValue(0.0)
        self.max_price_input.setValue(0.0)
        for widget in (self.free_check, self.min_reviews_spin, self.min_bayes_spin, self.max_price_input):
            widget.blockSignals(False)
        self._browse_query = ""
        self._browse_genre = ""
        self._browse_tag = ""
        self._browse_platform = ""
        self._browse_free_only = False
        self._browse_min_reviews = 0
        self._browse_min_bayes = 0.0
        self._browse_max_price = 0.0
        self._browse_limit = 36
        self._refresh_browse()

    def _browse_filters(self) -> Filters:
        return Filters(
            genres=[self._browse_genre] if self._browse_genre else [],
            tags=[self._browse_tag] if self._browse_tag else [],
            platforms=[self._browse_platform] if self._browse_platform else [],
            free_only=self._browse_free_only,
            max_price=self._browse_max_price if self._browse_max_price > 0 else None,
            min_reviews=self._browse_min_reviews,
            min_bayes=self._browse_min_bayes,
        )

    def _refresh_browse(self) -> None:
        filters = self._browse_filters()
        total = self.core.count_matching(self._browse_query, filters)
        appids = self.core.search_games(self._browse_query, filters, limit=self._browse_limit)
        _clear_layout(self.grid_layout)
        for appid in appids:
            card = GameCard(self.core, appid, rating=self.ratings.get(appid))
            card.selectRequested.connect(self.select_game)
            self.grid_layout.addWidget(card)
        self.results_label.setText(f"Showing {len(appids)} of {total:,} matching games")
        self.more_button.setVisible(len(appids) < total)

    def _show_more(self) -> None:
        self._browse_limit += 36
        self._refresh_browse()

    def select_game(self, appid: int) -> None:
        self.selected_appid = int(appid)
        self._render_profile()
        self.browse_container.setVisible(False)
        self.profile_container.setVisible(True)

    def scroll_to_recommendations(self) -> None:
        if hasattr(self, "rec_controls_panel"):
            content = self.scroll.widget()
            top = self.rec_controls_panel.mapTo(content, QPoint(0, 0)).y()
            self.scroll.verticalScrollBar().setValue(max(0, top - 16))

    def clear_selection(self) -> None:
        self.selected_appid = None
        self.profile_container.setVisible(False)
        self.browse_container.setVisible(True)
        self._refresh_browse()

    def set_ratings(self, ratings: dict[int, float]) -> None:
        self.ratings = ratings
        if self.selected_appid is not None:
            self._render_profile()
        self._refresh_browse()

    def _render_profile(self) -> None:
        _clear_layout(self.profile_layout)
        if self.selected_appid is None:
            return
        summary = self.core.game_summary(self.selected_appid)
        if summary is None:
            self.banner.show_message("Selected game is no longer available.", "warning")
            return

        back_row = QHBoxLayout()
        back_button = QPushButton("Back to browsing")
        back_button.setObjectName("GhostButton")
        back_button.setIcon(icon("arrow-left", PALETTE["text_muted"], 16))
        back_button.clicked.connect(self.clear_selection)
        back_row.addWidget(back_button)
        back_row.addStretch(1)
        back_widget = QWidget()
        back_widget.setLayout(back_row)
        self.profile_layout.addWidget(back_widget)

        profile = QFrame()
        profile.setObjectName("ProfilePanel")
        profile_layout = QVBoxLayout(profile)
        profile_layout.setContentsMargins(18, 18, 18, 18)
        profile_layout.setSpacing(14)

        top = QHBoxLayout()
        top.setSpacing(18)
        image = ImageLabel(360, 168)
        image.set_url(summary.header_image)
        top.addWidget(image, alignment=Qt.AlignmentFlag.AlignTop)

        info = QVBoxLayout()
        info.setSpacing(6)
        name_label = QLabel(summary.name)
        name_label.setFont(display_font(30))
        name_label.setWordWrap(True)
        info.addWidget(name_label)

        platforms = [name for name, flag in (("Windows", summary.windows), ("Mac", summary.mac), ("Linux", summary.linux)) if flag]
        meta = QLabel(
            f"AppID {summary.appid}  ·  Released {summary.release_year}  ·  {price_label(summary.price)}  ·  "
            + (", ".join(platforms) if platforms else "No platform data")
        )
        meta.setObjectName("Muted")
        meta.setWordWrap(True)
        info.addWidget(meta)

        metrics = QHBoxLayout()
        metrics.setSpacing(28)
        metrics.addWidget(Stat(f"{summary.bayes_rating:.4f}", "Bayes rating"))
        metrics.addWidget(Stat(f"{summary.total_reviews:,}", "Total reviews"))
        metrics.addWidget(Stat(price_label(summary.price), "Price"))
        metrics.addWidget(Stat(str(summary.release_year), "Release year"))
        metrics.addStretch(1)
        info.addLayout(metrics)

        info.addWidget(_pill_flow("Genres", list(summary.genres[:8])))
        tag_items = list(summary.tags[:10])
        if len(summary.tags) > 10:
            tag_items.append(f"+{len(summary.tags) - 10} more")
        info.addWidget(_pill_flow("Tags", tag_items))

        if summary.description:
            description = QLabel(summary.description)
            description.setObjectName("CardBody")
            description.setWordWrap(True)
            info.addWidget(description)

        rating_row = QHBoxLayout()
        rating_row.setSpacing(10)
        rating_caption = QLabel("Your rating")
        rating_caption.setObjectName("Muted")
        rating_row.addWidget(rating_caption)
        control = RatingControl(summary.appid, self.ratings.get(summary.appid))
        control.ratingChanged.connect(self._on_rating_changed)
        control.ratingRemoved.connect(self._on_rating_removed)
        rating_row.addWidget(control, 1)
        info.addLayout(rating_row)

        top.addLayout(info, 1)
        profile_layout.addLayout(top)

        if summary.screenshots:
            shots = QHBoxLayout()
            shots.setSpacing(10)
            for url in summary.screenshots[:4]:
                shot = ImageLabel(190, 107)
                shot.set_url(url)
                shots.addWidget(shot)
            shots.addStretch(1)
            profile_layout.addLayout(shots)

        self.profile_layout.addWidget(profile)

        rec_header = QLabel("Recommendations")
        rec_header.setObjectName("SectionTitle")
        self.profile_layout.addWidget(rec_header)

        controls_panel = QFrame()
        controls_panel.setObjectName("Panel")
        controls_layout = QVBoxLayout(controls_panel)
        controls_layout.setContentsMargins(14, 12, 14, 12)
        self.rec_controls = RecommendationControls(self.core)
        self.rec_controls.changed.connect(self._refresh_recommendations)
        controls_layout.addWidget(self.rec_controls)
        self.rec_controls_panel = controls_panel
        self.profile_layout.addWidget(controls_panel)

        self.rec_caption = QLabel("")
        self.rec_caption.setObjectName("Muted")
        self.profile_layout.addWidget(self.rec_caption)

        self.rec_container = QWidget()
        self.rec_layout = FlowLayout(self.rec_container, spacing=16)
        self.profile_layout.addWidget(self.rec_container)

        self._refresh_recommendations()

    def _on_rating_changed(self, appid: int, rating: float) -> None:
        self.ratings[int(appid)] = float(rating)
        self.rating_changed.emit(int(appid), float(rating))
        self._render_profile()

    def _on_rating_removed(self, appid: int) -> None:
        self.ratings.pop(int(appid), None)
        self.rating_removed.emit(int(appid))
        self._render_profile()

    rating_changed = Signal(int, float)
    rating_removed = Signal(int)

    def _refresh_recommendations(self) -> None:
        if self.selected_appid is None:
            return
        model_name = self.rec_controls.model_name()
        num_recs = self.rec_controls.num_recs()
        filters = self.rec_controls.filters()
        recs = self.core.recommend_for_game(self.selected_appid, model_name, num_recs, filters)
        _clear_layout(self.rec_layout)
        for rec in recs:
            card = GameCard(self.core, rec.appid, rating=self.ratings.get(rec.appid), recommendation=rec)
            card.selectRequested.connect(self.select_game)
            self.rec_layout.addWidget(card)
        if recs:
            self.rec_caption.setText(
                f"Showing {len(recs)} recommendations with {self.core.display_name(model_name)}"
            )
        else:
            self.rec_caption.setText("No recommendations match the current filters.")


class ForYouPage(QWidget):
    selectRequested = Signal(int)

    def __init__(self, core: RecommenderCore, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.core = core
        self.ratings: dict[int, float] = {}
        self.owned_appids: list[int] = []
        self.use_library = False
        self._built = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        self.layout_main = QVBoxLayout(content)
        self.layout_main.setContentsMargins(32, 26, 32, 32)
        self.layout_main.setSpacing(16)
        scroll.setWidget(content)
        root.addWidget(scroll)

        self.layout_main.addWidget(
            PageHeader(
                "For You",
                "Personal recommendations from the games you rated. Ratings above 5.5 pull similar games up, ratings below push them down.",
            )
        )
        self.banner = Banner()
        self.layout_main.addWidget(self.banner)

        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        self.body_layout.setSpacing(14)
        self.layout_main.addWidget(self.body)

    def set_state(self, ratings: dict[int, float], owned_appids: list[int]) -> None:
        self.ratings = ratings
        self.owned_appids = owned_appids
        self._rebuild()

    def _profile(self) -> dict[int, float]:
        profile = dict(self.ratings)
        if self.use_library and self.owned_appids:
            for appid in self.owned_appids:
                if appid not in profile and self.core.row_for_appid(appid) is not None:
                    profile[appid] = 7.0
        return profile

    def _rebuild(self) -> None:
        _clear_layout(self.body_layout)
        profile = self._profile()
        if not profile:
            empty = EmptyState(
                "heart",
                "No ratings yet",
                "Rate a few games on the Browse page and they will shape a personal recommendation list here. "
                "You can also sign in with Steam to import your library.",
            )
            self.body_layout.addWidget(empty)
            return

        summary = QFrame()
        summary.setObjectName("Panel")
        summary_layout = QVBoxLayout(summary)
        summary_layout.setContentsMargins(14, 12, 14, 12)
        summary_layout.setSpacing(8)
        caption = QLabel(
            f"Based on {len(self.ratings)} rated game(s)"
            + (f" + {len(self.owned_appids)} Steam library games" if self.use_library and self.owned_appids else "")
        )
        caption.setObjectName("Muted")
        summary_layout.addWidget(caption)

        chips_holder = QWidget()
        chips = FlowLayout(chips_holder, spacing=6)
        for appid, rating in list(self.ratings.items())[:8]:
            row_id = self.core.row_for_appid(appid)
            if row_id is None:
                continue
            chips.addWidget(Pill(f"{_elide(self.core.name_col[row_id], 28)} · {rating:g}/10", "accent"))
        summary_layout.addWidget(chips_holder)
        summary.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)

        if self.owned_appids:
            library_check = QCheckBox(f"Include my Steam library ({len(self.owned_appids)} games) as 7/10")
            library_check.setChecked(self.use_library)
            library_check.toggled.connect(self._on_library_toggled)
            summary_layout.addWidget(library_check)
        self.body_layout.addWidget(summary)

        controls_panel = QFrame()
        controls_panel.setObjectName("Panel")
        controls_layout = QVBoxLayout(controls_panel)
        controls_layout.setContentsMargins(14, 12, 14, 12)
        self.controls = RecommendationControls(self.core)
        self.controls.changed.connect(self._refresh)
        controls_layout.addWidget(self.controls)
        self.body_layout.addWidget(controls_panel)

        self.caption = QLabel("")
        self.caption.setObjectName("Muted")
        self.body_layout.addWidget(self.caption)
        self.grid_container = QWidget()
        self.grid_layout = FlowLayout(self.grid_container, spacing=16)
        self.body_layout.addWidget(self.grid_container)
        self.body_layout.addStretch(1)
        self._refresh()

    def _on_library_toggled(self, checked: bool) -> None:
        self.use_library = checked
        self._rebuild()

    def _refresh(self) -> None:
        if not hasattr(self, "grid_layout"):
            return
        profile = self._profile()
        model_name = self.controls.model_name()
        recs = self.core.recommend_for_profile(profile, model_name, self.controls.num_recs(), self.controls.filters())
        _clear_layout(self.grid_layout)
        for rec in recs:
            card = GameCard(self.core, rec.appid, rating=self.ratings.get(rec.appid), recommendation=rec)
            card.selectRequested.connect(self.selectRequested.emit)
            self.grid_layout.addWidget(card)
        if recs:
            self.caption.setText(f"Showing {len(recs)} recommendations with {self.core.display_name(model_name)}")
        else:
            self.caption.setText("No recommendations match the current filters.")


class MyRatingsPage(QWidget):
    openRequested = Signal(int)
    ratingRemoved = Signal(int)

    def __init__(self, core: RecommenderCore, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.core = core
        self.ratings: dict[int, float] = {}
        self.signed_in = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        self.layout_main = QVBoxLayout(content)
        self.layout_main.setContentsMargins(32, 26, 32, 32)
        self.layout_main.setSpacing(16)
        scroll.setWidget(content)
        root.addWidget(scroll)

        self.layout_main.addWidget(PageHeader("My Ratings", "Manage the games you rated. Ratings drive the For You page."))
        self.banner = Banner()
        self.layout_main.addWidget(self.banner)
        self.list_container = QWidget()
        self.list_layout = QVBoxLayout(self.list_container)
        self.list_layout.setContentsMargins(0, 0, 0, 0)
        self.list_layout.setSpacing(10)
        self.layout_main.addWidget(self.list_container)
        self.layout_main.addStretch(1)

    def set_state(self, ratings: dict[int, float], signed_in: bool) -> None:
        self.ratings = ratings
        self.signed_in = signed_in
        self._rebuild()

    def _rebuild(self) -> None:
        _clear_layout(self.list_layout)
        if self.signed_in:
            self.banner.show_message(
                "Signed in with Steam: your ratings are saved locally for this Steam account and restored on the next sign-in.",
                "success",
            )
        else:
            self.banner.show_message(
                "Ratings are kept for this session only. Sign in with Steam if you want them saved.",
                "info",
            )
        if not self.ratings:
            self.list_layout.addWidget(
                EmptyState("star", "No ratings yet", "Open a game on the Browse page and set a rating from 1 to 10.")
            )
            return
        for appid, rating in sorted(self.ratings.items(), key=lambda kv: (-kv[1], kv[0])):
            summary = self.core.game_summary(appid)
            if summary is None:
                continue
            row = QFrame()
            row.setObjectName("Row")
            layout = QHBoxLayout(row)
            layout.setContentsMargins(12, 10, 12, 10)
            layout.setSpacing(14)
            image = ImageLabel(150, 70)
            image.set_url(summary.header_image)
            layout.addWidget(image)

            info = QVBoxLayout()
            info.setSpacing(3)
            name = QLabel(_elide(summary.name, 60))
            name.setObjectName("CardTitle")
            name.setToolTip(summary.name)
            info.addWidget(name)
            meta = QLabel(f"{summary.release_year}  ·  {price_label(summary.price)}  ·  Bayes {summary.bayes_rating:.3f}  ·  {summary.total_reviews:,} reviews")
            meta.setObjectName("CardMeta")
            info.addWidget(meta)
            info.addWidget(StarRating(rating))
            layout.addLayout(info, 1)

            rating_label = QLabel(f"{rating:g} / 10")
            rating_label.setObjectName("MetricValue")
            layout.addWidget(rating_label)

            open_button = QPushButton("Open")
            open_button.setObjectName("SecondaryButton")
            open_button.clicked.connect(lambda _=False, a=appid: self.openRequested.emit(int(a)))
            layout.addWidget(open_button)

            remove_button = QPushButton("Remove")
            remove_button.setObjectName("DangerButton")
            remove_button.clicked.connect(lambda _=False, a=appid: self.ratingRemoved.emit(int(a)))
            layout.addWidget(remove_button)
            self.list_layout.addWidget(row)


class LeaderboardsPage(QWidget):
    def __init__(self, core: RecommenderCore, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.core = core
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(32, 26, 32, 32)
        layout.setSpacing(16)
        scroll.setWidget(content)
        root.addWidget(scroll)

        layout.addWidget(
            PageHeader(
                "Leaderboards",
                "All 11 evaluated models on 350 query games. The top five (three hybrids and two rerankers) are selectable in the app.",
            )
        )

        layout.addWidget(self._section_title("Selectable models"))
        layout.addWidget(self._build_table(core.selectable_leaderboard, highlight_selected=True))
        layout.addWidget(self._section_title("All models"))
        layout.addWidget(self._build_table(core.leaderboard, highlight_selected=False))

    def _section_title(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("SectionTitle")
        return label

    def _build_table(self, frame, highlight_selected: bool) -> QTableWidget:
        columns = [
            ("model", "Model"),
            ("selection_score", "Score"),
            ("ndcg_at_10", "NDCG@10"),
            ("precision_at_10", "P@10"),
            ("recall_at_10", "R@10"),
            ("overlap_at_10", "Overlap"),
            ("tag_recovery_at_10", "Tag rec"),
            ("quality_at_10", "Quality"),
            ("quality_guardrail_at_10", "Guardrail"),
            ("diversity_at_10", "Diversity"),
            ("avg_latency_ms", "Latency ms"),
        ]
        available = [(key, label) for key, label in columns if key in frame.columns]
        table = QTableWidget(len(frame), len(available))
        table.setHorizontalHeaderLabels([label for _, label in available])
        table.verticalHeader().setVisible(False)
        table.verticalHeader().setDefaultSectionSize(34)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        table.setAlternatingRowColors(True)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        table.setFixedHeight(table.horizontalHeader().sizeHint().height() + 34 * len(frame) + 4)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        for col in range(1, len(available)):
            table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        table.horizontalHeader().setStretchLastSection(True)
        for row_index, (_, row) in enumerate(frame.iterrows()):
            for col_index, (key, _) in enumerate(available):
                value = row[key]
                if key == "model":
                    text = self.core.display_name(str(value))
                elif key == "avg_latency_ms":
                    text = f"{float(value):.0f}"
                elif key == "selection_score":
                    text = f"{float(value):.4f}"
                else:
                    text = f"{float(value):.3f}"
                item = QTableWidgetItem(text)
                if key != "model":
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if highlight_selected and str(row["model"]) == self.core.selected_model:
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                table.setItem(row_index, col_index, item)
        return table
