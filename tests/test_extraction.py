import json

from app.llm.manager import ModelError
from app.memory.extraction import DiaryAnalyzer, parse_analysis_json, tidy_text


class FakeLLM:
    def __init__(self, reply: str | None = None, error: Exception | None = None):
        self.reply = reply
        self.error = error
        self.calls = 0

    def chat(self, *args, **kwargs):
        self.calls += 1
        if self.error:
            raise self.error
        return self.reply


def test_tidy_text_only_changes_surface():
    text = "i went to the park   it was nice"
    assert tidy_text(text) == "I went to the park it was nice."


def test_parse_json_strips_fences():
    raw = '```json\n{"title": "A day"}\n```'
    assert parse_analysis_json(raw)["title"] == "A day"


def test_rules_fallback_is_labelled(settings):
    llm = FakeLLM(error=ModelError("no model"))
    analyzer = DiaryAnalyzer(llm, settings)
    result = analyzer.analyze("i stayed home and read a book")
    assert result.source == "rules"
    assert result.warning == "no model"
    assert result.entry_text == "I stayed home and read a book."
    assert result.mood is None
    assert len(result.memories) == 1
    assert result.memories[0].text.startswith("I stayed home")


def test_llm_result_is_validated_and_clamped(settings):
    payload = {
        "title": "A quiet afternoon",
        "entry": "I sat by the window and read.",
        "mood": "calm",
        "mood_confidence": 3.4,
        "emotions": [{"label": "calm", "intensity": 2, "confidence": -1}],
        "events": ["read a book"],
        "people": [{"name": "Maya", "context": "called me"}],
        "thoughts": ["I needed the quiet"],
        "memories": [
            {"kind": "made-up", "text": "Maya called", "confidence": 0.7},
            {"kind": "daily", "text": "", "confidence": 0.7},
        ],
        "followups": ["Ask how Maya is"],
    }
    analyzer = DiaryAnalyzer(FakeLLM(json.dumps(payload)), settings)
    result = analyzer.analyze("raw words")
    assert result.source == "llm"
    assert result.mood_confidence == 1.0
    assert result.emotions[0].intensity == 1.0
    assert result.emotions[0].confidence == 0.0
    assert result.memories[0].kind == "daily"
    assert len(result.memories) == 1
    assert result.people[0].name == "Maya"
    assert result.entry_text == "I sat by the window and read."


def test_invalid_json_falls_back(settings):
    analyzer = DiaryAnalyzer(FakeLLM("not json at all"), settings)
    result = analyzer.analyze("hello there")
    assert result.source == "rules"
    assert "JSON" in (result.warning or "")
