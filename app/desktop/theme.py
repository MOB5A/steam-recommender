"""Visual theme for the Steam Recommender desktop application.

Warm charcoal surface, amber accent, cream text. Barlow Condensed (bundled)
carries page titles, card titles and numbers; Segoe UI carries body copy and
controls. Icons are authored 24x24 stroke SVGs rendered through QtSvg.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPainter, QPainterPath, QPixmap
from PySide6.QtSvg import QSvgRenderer

PALETTE = {
    "bg": "#15130f",
    "surface": "#1e1b16",
    "surface_alt": "#28241d",
    "surface_hover": "#332e25",
    "border": "#3a342a",
    "border_strong": "#574d3d",
    "text": "#f4ecdd",
    "text_muted": "#c2b6a2",
    "text_faint": "#9a8d79",
    "accent": "#f5a524",
    "accent_hover": "#ffb84d",
    "accent_pressed": "#d98a12",
    "accent_ink": "#1a1206",
    "positive": "#9bd67a",
    "warning": "#f5c451",
    "danger": "#f07a63",
    "star": "#f5a524",
}

DISPLAY_FONT = "Barlow Condensed"
BODY_FONT = "Segoe UI"

_FONT_FILES = (
    "BarlowCondensed-Medium.ttf",
    "BarlowCondensed-SemiBold.ttf",
    "BarlowCondensed-Bold.ttf",
)
_fonts_loaded = False

_ICONS: dict[str, str] = {
    "compass": '<circle cx="12" cy="12" r="9"/><polygon points="15.5,8.5 13.5,13.5 8.5,15.5 10.5,10.5"/>',
    "search": '<circle cx="11" cy="11" r="7"/><line x1="16.5" y1="16.5" x2="21" y2="21"/>',
    "heart": '<path d="M12 20s-7-4.4-7-10a4 4 0 0 1 7-2.6A4 4 0 0 1 19 10c0 5.6-7 10-7 10z"/>',
    "star": '<polygon points="12,3.5 14.6,9 20.5,9.8 16.2,14 17.2,20 12,17.2 6.8,20 7.8,14 3.5,9.8 9.4,9"/>',
    "list": '<line x1="8" y1="6" x2="21" y2="6"/><line x1="8" y1="12" x2="21" y2="12"/><line x1="8" y1="18" x2="21" y2="18"/><circle cx="4" cy="6" r="1"/><circle cx="4" cy="12" r="1"/><circle cx="4" cy="18" r="1"/>',
    "chart": '<line x1="4" y1="20" x2="20" y2="20"/><rect x="6" y="12" width="3" height="6"/><rect x="11" y="8" width="3" height="10"/><rect x="16" y="4" width="3" height="14"/>',
    "steam": '<circle cx="12" cy="12" r="9"/><circle cx="15.5" cy="9" r="2.2"/><circle cx="8" cy="15.5" r="1.8"/><line x1="9.5" y1="14.4" x2="13.6" y2="10.6"/>',
    "logout": '<path d="M10 4H5v16h5"/><polyline points="14,8 18,12 14,16"/><line x1="18" y1="12" x2="9" y2="12"/>',
    "user": '<circle cx="12" cy="8" r="4"/><path d="M4.5 20a7.5 7.5 0 0 1 15 0"/>',
    "filter": '<line x1="4" y1="7" x2="20" y2="7"/><line x1="4" y1="12" x2="20" y2="12"/><line x1="4" y1="17" x2="20" y2="17"/><circle cx="9" cy="7" r="2"/><circle cx="15" cy="12" r="2"/><circle cx="8" cy="17" r="2"/>',
    "chevron-down": '<polyline points="6,9 12,15 18,9"/>',
    "close": '<line x1="6" y1="6" x2="18" y2="18"/><line x1="18" y1="6" x2="6" y2="18"/>',
    "refresh": '<path d="M20 12a8 8 0 1 1-2.3-5.6"/><polyline points="20,4 20,9 15,9"/>',
    "gamepad": '<rect x="3" y="8" width="18" height="9" rx="4"/><line x1="8" y1="11" x2="8" y2="14"/><line x1="6.5" y1="12.5" x2="9.5" y2="12.5"/><circle cx="15.5" cy="11.5" r="1"/><circle cx="17.5" cy="13.5" r="1"/>',
    "check": '<polyline points="5,12.5 10,17.5 19,7.5"/>',
    "info": '<circle cx="12" cy="12" r="9"/><line x1="12" y1="11" x2="12" y2="16"/><circle cx="12" cy="8" r="1"/>',
    "trash": '<polyline points="4,7 20,7"/><path d="M9 7V4h6v3"/><path d="M6 7l1 13h10l1-13"/><line x1="10" y1="11" x2="10" y2="16"/><line x1="14" y1="11" x2="14" y2="16"/>',
    "spark": '<path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z"/>',
    "arrow-left": '<line x1="19" y1="12" x2="5" y2="12"/><polyline points="11,6 5,12 11,18"/>',
    "arrow-right": '<line x1="5" y1="12" x2="19" y2="12"/><polyline points="13,6 19,12 13,18"/>',
    "external": '<path d="M14 5h5v5"/><polyline points="19,5 11,13"/><path d="M10 7H6v11h11v-4"/>',
    "copy": '<rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h9"/>',
}


def fonts_dir() -> Path:
    if getattr(sys, "frozen", False):
        base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
        return base / "assets" / "fonts"
    return Path(__file__).resolve().parent.parent / "assets" / "fonts"


def load_fonts() -> None:
    global _fonts_loaded
    if _fonts_loaded:
        return
    _fonts_loaded = True
    directory = fonts_dir()
    for name in _FONT_FILES:
        path = directory / name
        if path.exists():
            QFontDatabase.addApplicationFont(str(path))


def _svg(name: str, color: str, stroke_width: float = 1.8) -> str:
    body = _ICONS.get(name, _ICONS["info"])
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="{stroke_width}" stroke-linecap="round" '
        f'stroke-linejoin="round">{body}</svg>'
    )


def icon(name: str, color: str | None = None, size: int = 20) -> QIcon:
    color = color or PALETTE["text_muted"]
    renderer = QSvgRenderer(QByteArray(_svg(name, color).encode("utf-8")))
    pixmap = QPixmap(QSize(size, size))
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    renderer.render(painter)
    painter.end()
    return QIcon(pixmap)


def brand_mark(size: int = 34) -> QPixmap:
    pixmap = QPixmap(QSize(size, size))
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    path = QPainterPath()
    radius = size * 0.26
    path.addRoundedRect(QRectF(0, 0, size, size), radius, radius)
    painter.fillPath(path, QColor(PALETTE["accent"]))
    inset = size * 0.17
    renderer = QSvgRenderer(QByteArray(_svg("steam", PALETTE["accent_ink"], 2.0).encode("utf-8")))
    renderer.render(painter, QRectF(inset, inset, size - 2 * inset, size - 2 * inset))
    painter.end()
    return pixmap


def display_font(size: int, weight: QFont.Weight = QFont.Weight.DemiBold, tracking: float = 0.0) -> QFont:
    font = QFont(DISPLAY_FONT, size)
    font.setWeight(weight)
    if tracking:
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, tracking)
    return font


def body_font(size: int = 10, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    font = QFont(BODY_FONT, size)
    font.setWeight(weight)
    return font


def build_stylesheet() -> str:
    p = PALETTE
    return f"""
    * {{
        font-family: "{BODY_FONT}";
        color: {p['text']};
        outline: none;
    }}
    QMainWindow, QWidget#Root {{
        background: {p['bg']};
    }}
    QWidget#TopBar {{
        background: {p['surface']};
        border-bottom: 1px solid {p['border']};
    }}
    QLabel#BrandTitle {{
        font-family: "{DISPLAY_FONT}";
        font-size: 23px;
        font-weight: 700;
        letter-spacing: 0.4px;
        color: {p['text']};
    }}
    QLabel#BrandSubtitle {{
        color: {p['text_faint']};
        font-size: 11px;
    }}
    QPushButton#NavTab {{
        background: transparent;
        border: none;
        border-bottom: 2px solid transparent;
        padding: 12px 14px 10px 14px;
        color: {p['text_muted']};
        font-size: 13px;
        font-weight: 600;
    }}
    QPushButton#NavTab:hover {{
        color: {p['text']};
    }}
    QPushButton#NavTab:checked {{
        color: {p['text']};
        border-bottom: 2px solid {p['accent']};
    }}
    QPushButton#NavTab:focus {{
        color: {p['text']};
    }}
    QLabel#PageTitle {{
        font-family: "{DISPLAY_FONT}";
        font-size: 36px;
        font-weight: 700;
        letter-spacing: 0.8px;
        color: {p['text']};
    }}
    QLabel#PageSubtitle {{
        color: {p['text_muted']};
        font-size: 13px;
    }}
    QLabel#SectionTitle {{
        font-family: "{DISPLAY_FONT}";
        font-size: 20px;
        font-weight: 600;
        letter-spacing: 0.3px;
        color: {p['text']};
    }}
    QLabel#Muted {{
        color: {p['text_muted']};
        font-size: 12px;
    }}
    QLabel#Faint {{
        color: {p['text_faint']};
        font-size: 11px;
    }}
    QLabel#StatValue {{
        font-family: "{DISPLAY_FONT}";
        font-size: 23px;
        font-weight: 600;
        color: {p['text']};
    }}
    QLabel#StatLabel {{
        color: {p['text_faint']};
        font-size: 10px;
        font-weight: 600;
        letter-spacing: 0.6px;
    }}
    QLabel#CardTitle {{
        font-family: "{DISPLAY_FONT}";
        font-size: 19px;
        font-weight: 600;
        color: {p['text']};
    }}
    QLabel#CardMeta {{
        color: {p['text_muted']};
        font-size: 12px;
    }}
    QLabel#CardBody {{
        color: {p['text_muted']};
        font-size: 12px;
    }}
    QLabel#CardStat {{
        color: {p['text']};
        font-size: 12px;
        font-weight: 600;
    }}
    QLabel#ScoreBadge {{
        background: {p['accent']};
        color: {p['accent_ink']};
        font-family: "{DISPLAY_FONT}";
        font-size: 16px;
        font-weight: 700;
        border-radius: 6px;
        padding: 1px 8px 2px 8px;
    }}
    QFrame#Panel, QFrame#Card, QFrame#ProfilePanel {{
        background: {p['surface']};
        border: 1px solid {p['border']};
        border-radius: 12px;
    }}
    QFrame#Card:hover {{
        border: 1px solid {p['border_strong']};
    }}
    QFrame#Row {{
        background: {p['surface']};
        border: 1px solid {p['border']};
        border-radius: 10px;
    }}
    QFrame#Row:hover {{
        border: 1px solid {p['border_strong']};
    }}
    QPushButton#PrimaryButton {{
        background: {p['accent']};
        color: {p['accent_ink']};
        border: 2px solid {p['accent']};
        border-radius: 8px;
        padding: 7px 14px;
        font-size: 13px;
        font-weight: 600;
    }}
    QPushButton#PrimaryButton:hover {{
        background: {p['accent_hover']};
        border-color: {p['accent_hover']};
    }}
    QPushButton#PrimaryButton:pressed {{
        background: {p['accent_pressed']};
        border-color: {p['accent_pressed']};
    }}
    QPushButton#PrimaryButton:focus {{
        border-color: {p['text']};
    }}
    QPushButton#PrimaryButton:disabled {{
        background: {p['surface_alt']};
        border-color: {p['surface_alt']};
        color: {p['text_faint']};
    }}
    QPushButton#SecondaryButton {{
        background: transparent;
        color: {p['text']};
        border: 1px solid {p['border_strong']};
        border-radius: 8px;
        padding: 8px 14px;
        font-size: 12px;
        font-weight: 600;
    }}
    QPushButton#SecondaryButton:hover {{
        background: {p['surface_hover']};
        border-color: {p['accent']};
    }}
    QPushButton#SecondaryButton:pressed {{
        background: {p['surface_alt']};
    }}
    QPushButton#SecondaryButton:focus {{
        border-color: {p['accent']};
    }}
    QPushButton#SecondaryButton:disabled {{
        color: {p['text_faint']};
        border-color: {p['border']};
    }}
    QPushButton#GhostButton {{
        background: transparent;
        color: {p['text_muted']};
        border: 1px solid transparent;
        border-radius: 8px;
        padding: 7px 10px;
        font-size: 12px;
        font-weight: 600;
    }}
    QPushButton#GhostButton:hover {{
        background: {p['surface_alt']};
        color: {p['text']};
    }}
    QPushButton#GhostButton:focus {{
        border-color: {p['border_strong']};
    }}
    QPushButton#LinkButton {{
        background: transparent;
        border: none;
        color: {p['accent']};
        padding: 4px 2px;
        font-size: 12px;
        font-weight: 600;
    }}
    QPushButton#LinkButton:hover {{
        color: {p['accent_hover']};
        text-decoration: underline;
    }}
    QPushButton#LinkButton:focus {{
        color: {p['accent_hover']};
        text-decoration: underline;
    }}
    QPushButton#DangerButton {{
        background: transparent;
        color: {p['danger']};
        border: 1px solid {p['border']};
        border-radius: 8px;
        padding: 7px 12px;
        font-size: 12px;
        font-weight: 600;
    }}
    QPushButton#DangerButton:hover {{
        border-color: {p['danger']};
        background: rgba(240, 122, 99, 0.10);
    }}
    QPushButton#DangerButton:focus {{
        border-color: {p['danger']};
    }}
    QPushButton#RatingCell {{
        background: {p['surface_alt']};
        color: {p['text_muted']};
        border: 1px solid {p['border']};
        border-radius: 6px;
        padding: 0;
        font-family: "{DISPLAY_FONT}";
        font-size: 16px;
        font-weight: 600;
    }}
    QPushButton#RatingCell:hover {{
        border-color: {p['accent']};
        color: {p['text']};
    }}
    QPushButton#RatingCell:checked {{
        background: {p['accent']};
        border-color: {p['accent']};
        color: {p['accent_ink']};
    }}
    QPushButton#RatingCell:focus {{
        border-color: {p['text']};
    }}
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
        background: {p['surface_alt']};
        border: 1px solid {p['border']};
        border-radius: 8px;
        padding: 8px 10px;
        color: {p['text']};
        font-size: 13px;
        selection-background-color: {p['accent']};
        selection-color: {p['accent_ink']};
    }}
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
        border: 1px solid {p['accent']};
    }}
    QLineEdit::placeholder {{
        color: {p['text_faint']};
    }}
    QComboBox::drop-down {{
        border: none;
        width: 26px;
    }}
    QComboBox QAbstractItemView {{
        background: {p['surface_alt']};
        border: 1px solid {p['border_strong']};
        selection-background-color: {p['surface_hover']};
        selection-color: {p['text']};
        outline: none;
        padding: 4px;
    }}
    QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
        width: 18px;
        border: none;
        background: transparent;
    }}
    QCheckBox {{
        color: {p['text_muted']};
        font-size: 12px;
        spacing: 8px;
    }}
    QCheckBox::indicator {{
        width: 16px;
        height: 16px;
        border-radius: 4px;
        border: 1px solid {p['border_strong']};
        background: {p['surface_alt']};
    }}
    QCheckBox::indicator:hover {{
        border-color: {p['accent']};
    }}
    QCheckBox::indicator:checked {{
        background: {p['accent']};
        border-color: {p['accent']};
    }}
    QScrollArea {{
        border: none;
        background: transparent;
    }}
    QScrollArea > QWidget > QWidget {{
        background: transparent;
    }}
    QScrollBar:vertical {{
        background: transparent;
        width: 10px;
        margin: 2px;
    }}
    QScrollBar::handle:vertical {{
        background: {p['border_strong']};
        border-radius: 4px;
        min-height: 30px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {p['text_faint']};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0;
    }}
    QScrollBar:horizontal {{
        background: transparent;
        height: 10px;
        margin: 2px;
    }}
    QScrollBar::handle:horizontal {{
        background: {p['border_strong']};
        border-radius: 4px;
        min-width: 30px;
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        width: 0;
    }}
    QTableWidget {{
        background: {p['surface']};
        alternate-background-color: {p['surface_alt']};
        border: 1px solid {p['border']};
        border-radius: 10px;
        gridline-color: {p['border']};
        color: {p['text']};
        font-size: 12px;
        selection-background-color: {p['surface_hover']};
        selection-color: {p['text']};
    }}
    QHeaderView::section {{
        background: {p['surface_alt']};
        color: {p['text_muted']};
        border: none;
        border-bottom: 1px solid {p['border']};
        padding: 8px 10px;
        font-size: 11px;
        font-weight: 600;
    }}
    QTableWidget::item {{
        padding: 6px 10px;
    }}
    QMenu {{
        background: {p['surface_alt']};
        border: 1px solid {p['border_strong']};
        border-radius: 8px;
        padding: 6px;
    }}
    QMenu::item {{
        padding: 8px 16px;
        border-radius: 6px;
        color: {p['text']};
        font-size: 12px;
    }}
    QMenu::item:selected {{
        background: {p['surface_hover']};
    }}
    QToolTip {{
        background: {p['surface_alt']};
        color: {p['text']};
        border: 1px solid {p['border_strong']};
        padding: 6px 8px;
    }}
    QDialog {{
        background: {p['surface']};
    }}
    QMessageBox {{
        background: {p['surface']};
    }}
    """
