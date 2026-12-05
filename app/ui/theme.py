"""Visual language: warm paper, ink text, one calm accent."""

from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QPalette

INK = "#26231F"
MUTED = "#7B7468"
PAPER = "#F6F3EC"
CARD = "#FFFDF8"
LINE = "#E3DACB"
ACCENT = "#2F5D50"
ACCENT_HOVER = "#386D5E"
ACCENT_SOFT = "#E4EEE8"
DANGER = "#9C3D2E"
AMBER = "#8A6420"
SIDEBAR = "#211F1B"

MOOD_POSITIVE = "#6F9B84"
MOOD_NEGATIVE = "#C08468"
MOOD_NEUTRAL = "#C2A96B"
MOOD_UNKNOWN = "#CFC6B6"


def mood_color(mood: str | None) -> QColor:
    if not mood:
        return QColor(MOOD_UNKNOWN)
    text = mood.lower()
    positive = (
        "happy", "joy", "calm", "grateful", "excited", "content", "hopeful",
        "proud", "loved", "relieved", "good", "great", "peaceful", "cheerful",
        "optimistic", "satisfied", "warm",
    )
    negative = (
        "sad", "anxious", "angry", "stress", "tired", "lonely", "frustrat",
        "afraid", "overwhelm", "down", "upset", "worried", "grief", "hurt",
        "exhaust", "nervous", "guilty", "angry", "annoyed", "low",
    )
    if any(word in text for word in positive):
        return QColor(MOOD_POSITIVE)
    if any(word in text for word in negative):
        return QColor(MOOD_NEGATIVE)
    return QColor(MOOD_NEUTRAL)


def apply_theme(app) -> None:
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(PAPER))
    palette.setColor(QPalette.WindowText, QColor(INK))
    palette.setColor(QPalette.Base, QColor(CARD))
    palette.setColor(QPalette.AlternateBase, QColor("#F1ECE2"))
    palette.setColor(QPalette.Text, QColor(INK))
    palette.setColor(QPalette.Button, QColor("#EDE8DE"))
    palette.setColor(QPalette.ButtonText, QColor(INK))
    palette.setColor(QPalette.Highlight, QColor(ACCENT_SOFT))
    palette.setColor(QPalette.HighlightedText, QColor(INK))
    palette.setColor(QPalette.ToolTipBase, QColor(CARD))
    palette.setColor(QPalette.ToolTipText, QColor(INK))
    app.setPalette(palette)

    font = QFont("Segoe UI", 10)
    font.setStyleStrategy(QFont.PreferAntialias)
    app.setFont(font)
    app.setStyleSheet(STYLESHEET)


STYLESHEET = f"""
QWidget {{
    color: {INK};
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 10pt;
}}
QMainWindow, QWidget#Content, QStackedWidget {{
    background: {PAPER};
}}
QWidget#Sidebar {{
    background: {SIDEBAR};
}}
QLabel#Brand {{
    color: #F8F5EF;
    font-family: Georgia, "Iowan Old Style", serif;
    font-size: 19pt;
}}
QLabel#BrandSub {{
    color: #8E877B;
    font-size: 8pt;
}}
QLabel#NavSection {{
    color: #6E675C;
    font-size: 7.5pt;
    font-weight: 600;
}}
QPushButton#Nav {{
    color: #C9C2B6;
    text-align: left;
    padding: 9px 14px;
    border: none;
    border-radius: 8px;
    background: transparent;
    font-size: 10pt;
}}
QPushButton#Nav:hover {{
    background: #2C2924;
    color: #F6F3EC;
}}
QPushButton#Nav:checked {{
    background: #35312B;
    color: #FFFFFF;
    font-weight: 600;
}}
QLabel#SidebarStatus {{
    color: #8E877B;
    font-size: 8pt;
}}
QLabel#PageTitle {{
    font-family: Georgia, "Iowan Old Style", serif;
    font-size: 22pt;
    color: {INK};
}}
QLabel#PageSub {{
    color: {MUTED};
    font-size: 9.5pt;
}}
QLabel#Section {{
    color: {MUTED};
    font-size: 8.5pt;
    font-weight: 600;
}}
QLabel#Muted {{
    color: {MUTED};
}}
QLabel#Hint {{
    color: {MUTED};
    font-size: 9pt;
}}
QLabel#Warning {{
    color: {AMBER};
    background: #FBF3DF;
    border: 1px solid #EAD9B4;
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 9pt;
}}
QLabel#Error {{
    color: {DANGER};
    background: #F9E9E4;
    border: 1px solid #EBCBC2;
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 9pt;
}}
QLabel#Timer {{
    font-family: Georgia, "Iowan Old Style", serif;
    font-size: 42pt;
    color: {INK};
}}
QLabel#BigNumber {{
    font-family: Georgia, "Iowan Old Style", serif;
    font-size: 20pt;
    color: {INK};
}}
QFrame#Card {{
    background: {CARD};
    border: 1px solid {LINE};
    border-radius: 14px;
}}
QFrame#BubbleUser {{
    background: {ACCENT_SOFT};
    border-radius: 13px;
}}
QFrame#BubbleAssistant {{
    background: {CARD};
    border: 1px solid {LINE};
    border-radius: 13px;
}}
QFrame#Divider {{
    background: {LINE};
    max-height: 1px;
    min-height: 1px;
    border: none;
}}
QPushButton {{
    background: #EDE7DC;
    border: 1px solid #DCD3C4;
    border-radius: 8px;
    padding: 7px 14px;
}}
QPushButton:hover {{
    background: #E5DED1;
}}
QPushButton:pressed {{
    background: #DDD4C5;
}}
QPushButton:disabled {{
    color: #A79F92;
    background: #F0EBE1;
}}
QPushButton#Primary {{
    background: {ACCENT};
    color: #FFFFFF;
    border: none;
    padding: 9px 18px;
    font-weight: 600;
}}
QPushButton#Primary:hover {{
    background: {ACCENT_HOVER};
}}
QPushButton#Primary:disabled {{
    background: #A9BFB6;
    color: #F0F3F1;
}}
QPushButton#Ghost {{
    background: transparent;
    border: 1px solid {LINE};
}}
QPushButton#Ghost:hover {{
    background: #F0EBE1;
}}
QPushButton#Danger {{
    color: {DANGER};
    background: transparent;
    border: 1px solid #E5CFC8;
}}
QPushButton#Danger:hover {{
    background: #F8E9E4;
}}
QPushButton#Record {{
    background: {ACCENT};
    color: white;
    border: none;
    border-radius: 28px;
    min-width: 56px;
    min-height: 56px;
    max-width: 56px;
    max-height: 56px;
    font-size: 18pt;
}}
QPushButton#Record:hover {{
    background: {ACCENT_HOVER};
}}
QPushButton#Record:checked {{
    background: {DANGER};
}}
QLineEdit, QPlainTextEdit, QTextEdit, QTextBrowser, QComboBox, QSpinBox,
QDoubleSpinBox, QDateEdit {{
    background: {CARD};
    border: 1px solid {LINE};
    border-radius: 8px;
    padding: 6px 8px;
    selection-background-color: #BFD6CA;
    selection-color: {INK};
}}
QLineEdit#TitleEdit[editing="false"] {{
    background: transparent;
    border: none;
    padding: 0;
    font-family: Georgia, "Iowan Old Style", serif;
    font-size: 18pt;
}}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QTextBrowser:focus,
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border: 1px solid {ACCENT};
}}
QComboBox::drop-down {{
    border: none;
    width: 20px;
}}
QComboBox QAbstractItemView {{
    background: {CARD};
    border: 1px solid {LINE};
    selection-background-color: {ACCENT_SOFT};
    outline: none;
}}
QListWidget, QTreeWidget {{
    background: transparent;
    border: none;
    outline: none;
}}
QListWidget::item {{
    padding: 8px 10px;
    border-radius: 8px;
    margin: 1px 0;
}}
QListWidget::item:hover {{
    background: #EFE9DD;
}}
QListWidget::item:selected {{
    background: #E6DECD;
    color: {INK};
}}
QTabWidget::pane {{
    border: 1px solid {LINE};
    border-radius: 12px;
    background: {CARD};
    top: -1px;
}}
QTabBar::tab {{
    background: transparent;
    color: {MUTED};
    padding: 8px 16px;
    border: none;
}}
QTabBar::tab:selected {{
    color: {INK};
    font-weight: 600;
    border-bottom: 2px solid {ACCENT};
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
    width: 9px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: #D3C9B8;
    border-radius: 4px;
    min-height: 30px;
}}
QScrollBar::handle:vertical:hover {{
    background: #BFB3A0;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 9px;
}}
QScrollBar::handle:horizontal {{
    background: #D3C9B8;
    border-radius: 4px;
    min-width: 30px;
}}
QToolTip {{
    background: {CARD};
    color: {INK};
    border: 1px solid {LINE};
    padding: 5px;
}}
QCheckBox {{
    spacing: 7px;
}}
QStatusBar {{
    background: transparent;
    color: {MUTED};
}}
"""
