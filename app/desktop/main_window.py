"""Main window, top navigation and Steam account controls."""

from __future__ import annotations

import threading
from typing import Optional

from PySide6.QtCore import QPoint, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .core import RecommenderCore
from .pages import BrowsePage, ForYouPage, LeaderboardsPage, MyRatingsPage
from .steam_auth import (
    SteamLoginServer,
    SteamSession,
    build_login_url,
    fetch_owned_games,
    fetch_profile,
    load_saved_ratings,
    save_ratings,
)
from .theme import PALETTE, brand_mark, display_font, icon
from .widgets import Banner


class ApiKeyDialog(QDialog):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import Steam library")
        self.setModal(True)
        self.setFixedWidth(480)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(12)

        title = QLabel("Import your Steam library")
        title.setFont(display_font(22))
        layout.addWidget(title)

        note = QLabel(
            "Enter a Steam Web API key to read your owned games. The key is used for this session only "
            "and is never saved to disk. Leave it empty to try your public profile games list instead."
        )
        note.setObjectName("Muted")
        note.setWordWrap(True)
        layout.addWidget(note)

        self.key_input = QLineEdit()
        self.key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_input.setPlaceholderText("Steam Web API key (optional)")
        layout.addWidget(self.key_input)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        buttons.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.setObjectName("GhostButton")
        cancel.clicked.connect(self.reject)
        accept = QPushButton("Import library")
        accept.setObjectName("PrimaryButton")
        accept.clicked.connect(self.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(accept)
        layout.addLayout(buttons)

    def api_key(self) -> str:
        return self.key_input.text().strip()


class SteamLoginDialog(QDialog):
    """Non-modal helper shown while the browser completes the Steam sign-in."""

    timedOut = Signal()

    def __init__(self, login_url: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.login_url = login_url
        self.setWindowTitle("Sign in through Steam")
        self.setModal(False)
        self.setFixedWidth(540)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(12)

        title = QLabel("Finish sign-in in your browser")
        title.setFont(display_font(22))
        layout.addWidget(title)

        note = QLabel(
            "Steam opened in your default browser. If nothing happened, open the link below or paste it "
            "into another browser. This window closes as soon as Steam returns to the app."
        )
        note.setObjectName("Muted")
        note.setWordWrap(True)
        layout.addWidget(note)

        self.url_edit = QLineEdit(login_url)
        self.url_edit.setReadOnly(True)
        self.url_edit.setCursorPosition(0)
        layout.addWidget(self.url_edit)

        self.status_label = QLabel("Waiting for Steam…")
        self.status_label.setObjectName("Faint")
        layout.addWidget(self.status_label)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        open_button = QPushButton("Open in browser")
        open_button.setObjectName("SecondaryButton")
        open_button.setIcon(icon("external", PALETTE["text"], 15))
        open_button.setCursor(Qt.CursorShape.PointingHandCursor)
        open_button.clicked.connect(self._open)
        copy_button = QPushButton("Copy link")
        copy_button.setObjectName("SecondaryButton")
        copy_button.setIcon(icon("copy", PALETTE["text"], 15))
        copy_button.setCursor(Qt.CursorShape.PointingHandCursor)
        copy_button.clicked.connect(self._copy)
        cancel_button = QPushButton("Cancel")
        cancel_button.setObjectName("GhostButton")
        cancel_button.setCursor(Qt.CursorShape.PointingHandCursor)
        cancel_button.clicked.connect(self.reject)
        buttons.addWidget(open_button)
        buttons.addWidget(copy_button)
        buttons.addStretch(1)
        buttons.addWidget(cancel_button)
        layout.addLayout(buttons)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(180_000)
        self._timer.timeout.connect(self._on_timeout)
        self._timer.start()

    def _open(self) -> None:
        QDesktopServices.openUrl(QUrl(self.login_url))

    def _copy(self) -> None:
        QGuiApplication.clipboard().setText(self.login_url)
        self.status_label.setText("Link copied to clipboard.")

    def _on_timeout(self) -> None:
        self.status_label.setText("Sign-in timed out. Close this window and try again.")
        self.timedOut.emit()


class MainWindow(QMainWindow):
    steam_login_finished = Signal(object, str)
    library_import_finished = Signal(object, str)

    def __init__(self, core: RecommenderCore) -> None:
        super().__init__()
        self.core = core
        self.ratings: dict[int, float] = {}
        self.session: Optional[SteamSession] = None
        self.owned_appids: list[int] = []
        self._login_server: Optional[SteamLoginServer] = None
        self._login_dialog: Optional[SteamLoginDialog] = None

        self.setWindowTitle("Steam Recommender")
        self.resize(1440, 900)
        self.setMinimumSize(1120, 720)

        root = QWidget()
        root.setObjectName("Root")
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        self.setCentralWidget(root)

        root_layout.addWidget(self._build_top_bar())

        self.stack = QStackedWidget()
        self.browse_page = BrowsePage(core)
        self.for_you_page = ForYouPage(core)
        self.my_ratings_page = MyRatingsPage(core)
        self.leaderboards_page = LeaderboardsPage(core)
        self.stack.addWidget(self.browse_page)
        self.stack.addWidget(self.for_you_page)
        self.stack.addWidget(self.my_ratings_page)
        self.stack.addWidget(self.leaderboards_page)
        root_layout.addWidget(self.stack, 1)

        self.browse_page.rating_changed.connect(self._on_rating_changed)
        self.browse_page.rating_removed.connect(self._on_rating_removed)
        self.my_ratings_page.ratingRemoved.connect(self._on_rating_removed)
        self.my_ratings_page.openRequested.connect(self._open_game)
        self.for_you_page.selectRequested.connect(self._open_game)
        self.steam_login_finished.connect(self._on_steam_login_finished)
        self.library_import_finished.connect(self._on_library_import_finished)

        self._refresh_account_panel()
        self._switch_page(0)

    # ------------------------------------------------------------------
    # Top bar
    # ------------------------------------------------------------------
    def _build_top_bar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("TopBar")
        bar.setFixedHeight(68)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(24, 0, 24, 0)
        layout.setSpacing(10)

        brand = QHBoxLayout()
        brand.setSpacing(10)
        logo = QLabel()
        logo.setPixmap(brand_mark(34))
        brand.addWidget(logo)
        brand_text = QVBoxLayout()
        brand_text.setSpacing(0)
        title = QLabel("Steam Recommender")
        title.setObjectName("BrandTitle")
        subtitle = QLabel(f"{len(self.core.games):,} games · runs locally")
        subtitle.setObjectName("BrandSubtitle")
        brand_text.addWidget(title)
        brand_text.addWidget(subtitle)
        brand.addLayout(brand_text)
        layout.addLayout(brand)
        layout.addSpacing(28)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        nav_items = [
            ("Browse", "compass"),
            ("For You", "heart"),
            ("My Ratings", "star"),
            ("Leaderboards", "chart"),
        ]
        for index, (label, _icon_name) in enumerate(nav_items):
            button = QPushButton(label)
            button.setObjectName("NavTab")
            button.setCheckable(True)
            button.setFixedHeight(68)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda _=False, i=index: self._switch_page(i))
            self.nav_group.addButton(button, index)
            layout.addWidget(button)

        layout.addStretch(1)

        self.account_area = QWidget()
        self.account_layout = QHBoxLayout(self.account_area)
        self.account_layout.setContentsMargins(0, 0, 0, 0)
        self.account_layout.setSpacing(8)
        layout.addWidget(self.account_area)
        return bar

    def _refresh_account_panel(self) -> None:
        while self.account_layout.count():
            item = self.account_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        if self.session is None:
            sign_in = QPushButton("Sign in through Steam")
            sign_in.setObjectName("SecondaryButton")
            sign_in.setIcon(icon("steam", PALETTE["accent"], 16))
            sign_in.setCursor(Qt.CursorShape.PointingHandCursor)
            sign_in.setToolTip("Optional: saves your ratings locally and imports your Steam library.")
            sign_in.clicked.connect(self._start_steam_login)
            self.account_layout.addWidget(sign_in)
            return

        account_button = QPushButton(self.session.persona_name or "Steam account")
        account_button.setObjectName("SecondaryButton")
        account_button.setIcon(icon("steam", PALETTE["accent"], 16))
        account_button.setCursor(Qt.CursorShape.PointingHandCursor)
        account_button.setToolTip(f"SteamID {self.session.steamid64}")
        account_button.clicked.connect(lambda: self._open_account_menu(account_button))
        self.account_layout.addWidget(account_button)

    def _open_account_menu(self, anchor: QPushButton) -> None:
        menu = QMenu(self)
        import_action = menu.addAction(icon("refresh", PALETTE["text"], 15), "Import Steam library…")
        import_action.triggered.connect(self._import_library)
        menu.addSeparator()
        sign_out_action = menu.addAction(icon("logout", PALETTE["text_muted"], 15), "Sign out")
        sign_out_action.triggered.connect(self._sign_out)
        menu.exec(anchor.mapToGlobal(QPoint(0, anchor.height() + 6)))

    def _show_banner(self, text: str, tone: str = "info") -> None:
        for page in (self.browse_page, self.for_you_page, self.my_ratings_page):
            banner = getattr(page, "banner", None)
            if banner is not None:
                banner.show_message(text, tone)

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------
    def _switch_page(self, index: int) -> None:
        button = self.nav_group.button(index)
        if button is not None:
            button.setChecked(True)
        self.stack.setCurrentIndex(index)
        if index == 1:
            self.for_you_page.set_state(self.ratings, self.owned_appids)
        elif index == 2:
            self.my_ratings_page.set_state(self.ratings, self.session is not None)

    def _open_game(self, appid: int) -> None:
        self._switch_page(0)
        self.browse_page.select_game(appid)

    # ------------------------------------------------------------------
    # Ratings
    # ------------------------------------------------------------------
    def _persist_ratings(self) -> None:
        if self.session is not None:
            try:
                save_ratings(self.session.steamid64, self.ratings)
            except Exception:
                pass

    def _on_rating_changed(self, appid: int, rating: float) -> None:
        self.ratings[int(appid)] = float(rating)
        self._persist_ratings()
        self.browse_page.set_ratings(self.ratings)
        if self.stack.currentIndex() == 1:
            self.for_you_page.set_state(self.ratings, self.owned_appids)
        elif self.stack.currentIndex() == 2:
            self.my_ratings_page.set_state(self.ratings, self.session is not None)

    def _on_rating_removed(self, appid: int) -> None:
        self.ratings.pop(int(appid), None)
        self._persist_ratings()
        self.browse_page.set_ratings(self.ratings)
        if self.stack.currentIndex() == 1:
            self.for_you_page.set_state(self.ratings, self.owned_appids)
        elif self.stack.currentIndex() == 2:
            self.my_ratings_page.set_state(self.ratings, self.session is not None)

    # ------------------------------------------------------------------
    # Steam sign-in
    # ------------------------------------------------------------------
    def _start_steam_login(self) -> None:
        if self._login_server is not None:
            self._login_server.stop()
        if self._login_dialog is not None:
            self._login_dialog.close()
            self._login_dialog = None
        self._login_server = SteamLoginServer(self._emit_login_result)
        return_to = self._login_server.start()
        realm = return_to.rsplit("/callback", 1)[0]
        login_url = build_login_url(return_to, realm, self._login_server.state)
        QDesktopServices.openUrl(QUrl(login_url))
        dialog = SteamLoginDialog(login_url, self)
        dialog.rejected.connect(self._cancel_login)
        dialog.timedOut.connect(self._cancel_login)
        self._login_dialog = dialog
        dialog.show()
        self._show_banner("Complete the Steam sign-in in your browser, then return to this window.", "info")

    def _cancel_login(self) -> None:
        if self._login_server is not None:
            self._login_server.stop()
            self._login_server = None
        if self._login_dialog is not None:
            self._login_dialog.close()
            self._login_dialog = None

    def _emit_login_result(self, steamid64: Optional[str], error: str) -> None:
        self.steam_login_finished.emit(steamid64, error)

    def _on_profile_loaded(self, profile: dict, saved: dict) -> None:
        if self.session is None:
            return
        self.session.persona_name = profile.get("persona_name", "")
        self.session.avatar_url = profile.get("avatar_url", "")
        merged = dict(saved)
        merged.update(self.ratings)
        self.ratings = merged
        self._persist_ratings()
        self._refresh_account_panel()
        self.browse_page.set_ratings(self.ratings)
        self._show_banner(
            f"Signed in as {self.session.persona_name}. Ratings are saved locally for this Steam account.", "success"
        )

    def _import_library(self) -> None:
        if self.session is None:
            return
        dialog = ApiKeyDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        api_key = dialog.api_key()
        self.session.api_key = api_key  # session-only, never persisted
        steamid64 = self.session.steamid64
        self._show_banner("Importing your Steam library…", "info")

        def worker() -> None:
            try:
                owned = fetch_owned_games(steamid64, api_key=api_key or None)
                self.library_import_finished.emit(owned, "")
            except Exception:
                self.library_import_finished.emit(None, "Could not read your Steam library.")

        threading.Thread(target=worker, daemon=True).start()

    def _on_library_import_finished(self, owned: Optional[list], error: str) -> None:
        if owned is None:
            self._show_banner(
                "Could not import the Steam library. Make your Steam profile public or enter a Steam Web API key.",
                "warning",
            )
            return
        catalog_appids = [int(appid) for appid in owned if self.core.row_for_appid(int(appid)) is not None]
        self.owned_appids = catalog_appids
        self._show_banner(
            f"Imported {len(catalog_appids):,} games from your Steam library ({len(owned):,} owned in total). "
            "Open For You to use them.",
            "success",
        )
        if self.stack.currentIndex() == 1:
            self.for_you_page.set_state(self.ratings, self.owned_appids)

    def _sign_out(self) -> None:
        if self.session is not None:
            self.session.clear_secrets()
        self.session = None
        self.owned_appids = []
        self._refresh_account_panel()
        self.browse_page.set_ratings(self.ratings)
        self._show_banner("Signed out. Ratings are kept in memory for this session only.", "info")
        if self.stack.currentIndex() == 1:
            self.for_you_page.set_state(self.ratings, self.owned_appids)
        elif self.stack.currentIndex() == 2:
            self.my_ratings_page.set_state(self.ratings, False)

    # Signal overload: login result is either (steamid64, error) or (("profile", profile, saved), "")
    def _on_steam_login_finished(self, payload, error: str) -> None:  # type: ignore[override]
        if self._login_dialog is not None:
            self._login_dialog.close()
            self._login_dialog = None
        if isinstance(payload, tuple) and payload and payload[0] == "profile":
            self._on_profile_loaded(payload[1], payload[2])
            return
        if not payload:
            self._show_banner(error or "Steam sign-in was cancelled.", "warning")
            return
        steamid64 = str(payload)
        self.session = SteamSession(steamid64=steamid64)
        self._refresh_account_panel()
        self._show_banner("Signed in with Steam. Loading your profile…", "success")

        def worker() -> None:
            profile = fetch_profile(steamid64)
            saved = load_saved_ratings(steamid64)
            self.steam_login_finished.emit(("profile", profile, saved), "")

        threading.Thread(target=worker, daemon=True).start()
