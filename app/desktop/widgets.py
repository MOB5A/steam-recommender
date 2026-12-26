"""Reusable widgets for the Steam Recommender desktop application."""

from __future__ import annotations

import urllib.request
from collections import OrderedDict
from typing import Callable, Optional

from PySide6.QtCore import QPoint, QRect, QSize, Qt, QThreadPool, QRunnable, QObject, Signal
from PySide6.QtGui import QColor, QDoubleValidator, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLayoutItem,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from .theme import PALETTE, body_font, display_font, icon


# ----------------------------------------------------------------------
# Flow layout (wrapping grid of cards)
# ----------------------------------------------------------------------
class FlowLayout(QLayout):
    def __init__(self, parent: Optional[QWidget] = None, margin: int = 0, spacing: int = 16) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._spacing = spacing
        self.setContentsMargins(margin, margin, margin, margin)

    def addItem(self, item: QLayoutItem) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> Optional[QLayoutItem]:
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int) -> Optional[QLayoutItem]:
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self) -> Qt.Orientation:
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QSize:
        return self.minimumSize()

    def minimumSize(self) -> QSize:
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        size += QSize(margins.left() + margins.right(), margins.top() + margins.bottom())
        return size

    def _do_layout(self, rect: QRect, test_only: bool) -> int:
        margins = self.contentsMargins()
        effective = rect.adjusted(margins.left(), margins.top(), -margins.right(), -margins.bottom())
        x, y = effective.x(), effective.y()
        line_height = 0
        for item in self._items:
            item_size = item.sizeHint()
            next_x = x + item_size.width() + self._spacing
            if next_x - self._spacing > effective.right() and line_height > 0:
                x = effective.x()
                y = y + line_height + self._spacing
                next_x = x + item_size.width() + self._spacing
                line_height = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), item_size))
            x = next_x
            line_height = max(line_height, item_size.height())
        return y + line_height - rect.y() + margins.bottom()


class PriceInput(QLineEdit):
    """Optional price field: empty means no limit ("Any")."""

    valueChanged = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setPlaceholderText("Any")
        self.setFixedWidth(90)
        validator = QDoubleValidator(0.0, 200.0, 2, self)
        validator.setNotation(QDoubleValidator.Notation.StandardNotation)
        self.setValidator(validator)
        self.textChanged.connect(lambda _: self.valueChanged.emit())

    def value(self) -> float:
        text = self.text().strip().replace(",", ".")
        try:
            parsed = float(text)
        except ValueError:
            return 0.0
        return parsed if parsed > 0 else 0.0

    def setValue(self, value: float) -> None:
        self.blockSignals(True)
        self.setText("" if value <= 0 else f"{value:g}")
        self.blockSignals(False)


# ----------------------------------------------------------------------
# Async image loading with in-memory cache
# ----------------------------------------------------------------------
class _ImageSignals(QObject):
    loaded = Signal(str, QImage)


class _ImageTask(QRunnable):
    def __init__(self, url: str, signals: _ImageSignals) -> None:
        super().__init__()
        self.url = url
        self.signals = signals

    def run(self) -> None:
        try:
            request = urllib.request.Request(self.url, headers={"User-Agent": "SteamRecommender/1.0"})
            with urllib.request.urlopen(request, timeout=8) as response:
                data = response.read(2_500_000)
            image = QImage()
            if image.loadFromData(data):
                self.signals.loaded.emit(self.url, image)
        except Exception:
            return


class ImageCache(QObject):
    _instance: Optional["ImageCache"] = None

    def __init__(self) -> None:
        super().__init__()
        self._cache: "OrderedDict[str, QPixmap]" = OrderedDict()
        self._failed: set[str] = set()
        self._pending: set[str] = set()
        self._signals = _ImageSignals()
        self._signals.loaded.connect(self._on_loaded)
        self._listeners: dict[str, list[Callable[[QPixmap], None]]] = {}
        self._pool = QThreadPool.globalInstance()
        self._pool.setMaxThreadCount(6)

    @classmethod
    def instance(cls) -> "ImageCache":
        if cls._instance is None:
            cls._instance = ImageCache()
        return cls._instance

    def get(self, url: str, callback: Callable[[QPixmap], None]) -> Optional[QPixmap]:
        if not url:
            return None
        if url in self._cache:
            return self._cache[url]
        if url in self._failed:
            return None
        self._listeners.setdefault(url, []).append(callback)
        if url not in self._pending:
            self._pending.add(url)
            self._pool.start(_ImageTask(url, self._signals))
        return None

    def _on_loaded(self, url: str, image: QImage) -> None:
        self._pending.discard(url)
        pixmap = QPixmap.fromImage(image)
        self._cache[url] = pixmap
        while len(self._cache) > 240:
            self._cache.popitem(last=False)
        for callback in self._listeners.pop(url, []):
            try:
                callback(pixmap)
            except RuntimeError:
                continue

    def mark_failed(self, url: str) -> None:
        self._pending.discard(url)
        self._failed.add(url)
        self._listeners.pop(url, None)

    def pending_count(self) -> int:
        return len(self._pending)


def cover_pixmap(source: QPixmap, width: int, height: int) -> QPixmap:
    if source.isNull():
        return source
    scaled = source.scaled(width, height, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
    x = max(0, (scaled.width() - width) // 2)
    y = max(0, (scaled.height() - height) // 2)
    return scaled.copy(x, y, width, height)


class ImageLabel(QLabel):
    def __init__(self, width: int, height: int, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._width = width
        self._height = height
        self._url = ""
        self.setFixedSize(width, height)
        self.setScaledContents(False)
        self.setStyleSheet(
            f"background: {PALETTE['surface_alt']}; border-radius: 8px; color: {PALETTE['text_faint']};"
        )
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._show_placeholder()

    def _show_placeholder(self) -> None:
        self.setPixmap(QPixmap())
        self.setText("")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)

    def set_url(self, url: str) -> None:
        self._url = url or ""
        self._show_placeholder()
        if not self._url:
            return
        cached = ImageCache.instance().get(self._url, self._apply)
        if cached is not None:
            self._apply(cached)

    def _apply(self, pixmap: QPixmap) -> None:
        try:
            self.setPixmap(cover_pixmap(pixmap, self._width, self._height))
        except RuntimeError:
            pass


# ----------------------------------------------------------------------
# Small building blocks
# ----------------------------------------------------------------------
class Pill(QLabel):
    def __init__(self, text: str, tone: str = "neutral", parent: Optional[QWidget] = None) -> None:
        super().__init__(text, parent)
        colors = {
            "neutral": (PALETTE["surface_alt"], PALETTE["text_muted"], PALETTE["border"]),
            "accent": ("rgba(245, 165, 36, 0.14)", PALETTE["accent"], "rgba(245, 165, 36, 0.42)"),
            "positive": ("rgba(155, 214, 122, 0.12)", PALETTE["positive"], "rgba(155, 214, 122, 0.35)"),
            "warning": ("rgba(245, 196, 81, 0.12)", PALETTE["warning"], "rgba(245, 196, 81, 0.35)"),
            "danger": ("rgba(240, 122, 99, 0.12)", PALETTE["danger"], "rgba(240, 122, 99, 0.35)"),
        }
        bg, fg, border = colors.get(tone, colors["neutral"])
        self.setStyleSheet(
            f"background: {bg}; color: {fg}; border: 1px solid {border}; "
            "border-radius: 10px; padding: 3px 9px; font-size: 11px;"
        )
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)


class Stat(QWidget):
    """Inline statistic: large condensed value above a small tracked label."""

    def __init__(self, value: str, label: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        value_label = QLabel(value)
        value_label.setObjectName("StatValue")
        caption = QLabel(label.upper())
        caption.setObjectName("StatLabel")
        layout.addWidget(value_label)
        layout.addWidget(caption)
        self.value_label = value_label

    def set_value(self, value: str) -> None:
        self.value_label.setText(value)


class StarRating(QWidget):
    """Read-only 1-10 star strip used on cards and profile headers."""

    def __init__(self, rating: float, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._rating = max(1, min(10, int(round(float(rating)))))
        self.setFixedHeight(18)
        self.setMinimumWidth(110)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setFont(body_font(10))
        filled = QColor(PALETTE["star"])
        empty = QColor(PALETTE["border_strong"])
        for index in range(10):
            painter.setPen(filled if index < self._rating else empty)
            painter.drawText(index * 11, 13, "★")
        painter.end()


class RatingControl(QWidget):
    ratingChanged = Signal(int, float)
    ratingRemoved = Signal(int)

    def __init__(self, appid: int, current_rating: Optional[float], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.appid = int(appid)
        self._current = current_rating
        self._selected: Optional[int] = int(round(float(current_rating))) if current_rating else None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self._cells: list[QPushButton] = []
        for value in range(1, 11):
            cell = QPushButton(str(value))
            cell.setObjectName("RatingCell")
            cell.setCheckable(True)
            cell.setAutoExclusive(True)
            cell.setFixedSize(32, 32)
            cell.setCursor(Qt.CursorShape.PointingHandCursor)
            cell.setToolTip(f"Rate {value} out of 10")
            cell.clicked.connect(lambda _=False, v=value: self._select(v))
            if self._selected == value:
                cell.setChecked(True)
            self._cells.append(cell)
            layout.addWidget(cell)

        self.value_label = QLabel(self._value_text())
        self.value_label.setObjectName("StatValue")
        self.value_label.setFixedWidth(74)
        layout.addSpacing(6)
        layout.addWidget(self.value_label)

        self.save_button = QPushButton("Save rating")
        self.save_button.setObjectName("PrimaryButton")
        self.save_button.setEnabled(self._selected is not None)
        self.save_button.clicked.connect(self._save)
        self.remove_button = QPushButton("Remove")
        self.remove_button.setObjectName("DangerButton")
        self.remove_button.clicked.connect(self._remove)
        self.remove_button.setVisible(current_rating is not None)
        layout.addWidget(self.save_button)
        layout.addWidget(self.remove_button)
        layout.addStretch(1)

    def _value_text(self) -> str:
        return f"{self._selected} / 10" if self._selected is not None else "Not rated"

    def _select(self, value: int) -> None:
        self._selected = int(value)
        self.value_label.setText(self._value_text())
        self.save_button.setEnabled(True)

    def _save(self) -> None:
        if self._selected is None:
            return
        self._current = float(self._selected)
        self.remove_button.setVisible(True)
        self.ratingChanged.emit(self.appid, self._current)

    def _remove(self) -> None:
        self._current = None
        self._selected = None
        for cell in self._cells:
            cell.setChecked(False)
        self.value_label.setText(self._value_text())
        self.save_button.setEnabled(False)
        self.remove_button.setVisible(False)
        self.ratingRemoved.emit(self.appid)


class EmptyState(QWidget):
    def __init__(
        self,
        icon_name: str,
        title: str,
        text: str,
        action_text: Optional[str] = None,
        action: Optional[Callable[[], None]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 48, 24, 48)
        layout.setSpacing(10)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        badge = QLabel()
        badge.setPixmap(icon(icon_name, PALETTE["accent"], 38).pixmap(38, 38))
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_label = QLabel(title)
        title_label.setFont(display_font(22))
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        text_label = QLabel(text)
        text_label.setObjectName("Muted")
        text_label.setWordWrap(True)
        text_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        text_label.setMaximumWidth(460)
        layout.addWidget(badge)
        layout.addWidget(title_label)
        layout.addWidget(text_label)
        if action_text and action:
            button = QPushButton(action_text)
            button.setObjectName("PrimaryButton")
            button.clicked.connect(action)
            button.setFixedWidth(200)
            layout.addSpacing(6)
            layout.addWidget(button, alignment=Qt.AlignmentFlag.AlignCenter)


class Banner(QFrame):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setVisible(False)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 9, 12, 9)
        layout.setSpacing(10)
        self.icon_label = QLabel()
        self.text_label = QLabel()
        self.text_label.setWordWrap(True)
        self.close_button = QPushButton()
        self.close_button.setObjectName("GhostButton")
        self.close_button.setIcon(icon("close", PALETTE["text_muted"], 14))
        self.close_button.setFixedSize(28, 28)
        self.close_button.clicked.connect(self.hide)
        layout.addWidget(self.icon_label)
        layout.addWidget(self.text_label, 1)
        layout.addWidget(self.close_button)

    def show_message(self, text: str, tone: str = "info") -> None:
        tones = {
            "info": (PALETTE["accent"], "rgba(245, 165, 36, 0.10)", "rgba(245, 165, 36, 0.38)"),
            "success": (PALETTE["positive"], "rgba(155, 214, 122, 0.10)", "rgba(155, 214, 122, 0.35)"),
            "warning": (PALETTE["warning"], "rgba(245, 196, 81, 0.10)", "rgba(245, 196, 81, 0.35)"),
            "error": (PALETTE["danger"], "rgba(240, 122, 99, 0.10)", "rgba(240, 122, 99, 0.35)"),
        }
        fg, bg, border = tones.get(tone, tones["info"])
        self.setStyleSheet(f"Banner {{ background: {bg}; border: 1px solid {border}; border-radius: 10px; }}")
        self.icon_label.setPixmap(icon("info", fg, 18).pixmap(18, 18))
        self.text_label.setStyleSheet(f"color: {fg}; font-size: 12px;")
        self.text_label.setText(text)
        self.setVisible(True)


def price_label(price: float) -> str:
    return "Free" if float(price) == 0.0 else f"${float(price):.2f}"


def format_reviews(count: int) -> str:
    count = int(count)
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}K"
    return str(count)
