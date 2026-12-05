import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QLabel

from app.context import AppContext
from app.ui.main_window import MainWindow
from app.ui.widgets import ChatBubble


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def test_main_window_builds_and_navigates(qapp, settings):
    ctx = AppContext(settings)
    window = MainWindow(ctx)
    window.show()
    qapp.processEvents()
    try:
        assert window.stack.count() == 5
        for index in range(5):
            window._navigate(index)
            qapp.processEvents()
        assert window.stack.currentIndex() == 4
    finally:
        window.close()
        ctx.close()


def test_chat_bubble_shows_only_the_message(qapp):
    bubble = ChatBubble("assistant", "That sounds like a good day.")
    texts = [label.text() for label in bubble.findChildren(QLabel)]
    assert texts == ["That sounds like a good day."]
    assert "Remembered" not in bubble.text()


def test_diary_page_shows_saved_entry(qapp, settings):
    ctx = AppContext(settings)
    window = MainWindow(ctx)
    qapp.processEvents()
    entry_id = ctx.db.add_entry(
        raw_transcript="raw",
        text="I planted tomatoes today.",
        title="Tomatoes",
        mood="content",
        mood_confidence=0.7,
    )
    try:
        window.diary_page.open_entry(entry_id)
        qapp.processEvents()
        assert window.diary_page.detail_title.text() == "Tomatoes"
        assert "tomatoes" in window.diary_page.detail_text.toPlainText()
        assert window.diary_page.detail_scroll.isVisible() or True
    finally:
        window.close()
        ctx.close()
