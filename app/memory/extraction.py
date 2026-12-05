"""Turn a raw transcript into a readable entry plus structured memory.

The LLM is asked for strict JSON.  Every value is validated and clamped; if the
model is unavailable or returns something unusable, a clearly-labelled
rule-based cleanup is used instead of pretending the model ran.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from ..config import Settings
from ..llm.manager import LlamaServerManager, ModelError, ModelNotConfigured


@dataclass
class Emotion:
    label: str
    intensity: float | None = None
    confidence: float | None = None


@dataclass
class PersonMention:
    name: str
    context: str | None = None


@dataclass
class MemoryCandidate:
    kind: str
    text: str
    confidence: float = 0.5


@dataclass
class AnalysisResult:
    title: str
    entry_text: str
    raw_transcript: str
    mood: str | None = None
    mood_confidence: float | None = None
    summary: str | None = None
    emotions: list[Emotion] = field(default_factory=list)
    events: list[str] = field(default_factory=list)
    people: list[PersonMention] = field(default_factory=list)
    thoughts: list[str] = field(default_factory=list)
    memories: list[MemoryCandidate] = field(default_factory=list)
    followups: list[str] = field(default_factory=list)
    source: str = "rules"          # "llm" or "rules"
    warning: str | None = None

    def as_json(self) -> str:
        return json.dumps(
            {
                "title": self.title,
                "entry": self.entry_text,
                "mood": self.mood,
                "mood_confidence": self.mood_confidence,
                "summary": self.summary,
                "emotions": [
                    {
                        "label": e.label,
                        "intensity": e.intensity,
                        "confidence": e.confidence,
                    }
                    for e in self.emotions
                ],
                "events": self.events,
                "people": [
                    {"name": p.name, "context": p.context} for p in self.people
                ],
                "thoughts": self.thoughts,
                "memories": [
                    {"kind": m.kind, "text": m.text, "confidence": m.confidence}
                    for m in self.memories
                ],
                "followups": self.followups,
                "source": self.source,
            },
            ensure_ascii=False,
        )


SYSTEM_PROMPT = """You are the private diary editor inside a local voice-journal app.
You receive one raw speech transcript of the user talking about their day.

Rewrite it as a clear, readable first-person diary entry.
Rules you must follow:
- Preserve the user's meaning, opinions, humour, slang and personality. Do not sanitise their voice.
- Do not invent events, people, feelings, places or facts that are not in the transcript.
- If a detail is unclear or inaudible, leave it out instead of guessing.
- Keep it close to the original length; this is tidying, not a rewrite into an essay.
- Mood and emotions are interpretations. Give a confidence between 0 and 1, and never imply certainty.
- "memories" must only contain details explicitly present in the transcript.
  kind is one of: "daily" (what happened that day), "episodic" (a specific event or experience),
  "longterm" (a stable preference, relationship, goal or personal detail).
- "followups" are gentle topics worth revisiting later, only when the transcript supports them.
- Do not give advice, diagnoses, or motivational slogans.

Return ONLY a JSON object with exactly these keys:
{
  "title": "short title, max 8 words",
  "entry": "the cleaned diary entry",
  "mood": "one or two words, or null",
  "mood_confidence": 0.0,
  "summary": "one sentence summary, or null",
  "emotions": [{"label": "word", "intensity": 0.0, "confidence": 0.0}],
  "events": ["important event explicitly mentioned"],
  "people": [{"name": "name used in transcript", "context": "what they did or how they relate"}],
  "thoughts": ["significant thought or reflection the user expressed"],
  "memories": [{"kind": "daily", "text": "self-contained fact", "confidence": 0.0}],
  "followups": ["topic to revisit"]
}
No markdown, no commentary, JSON only."""


class DiaryAnalyzer:
    def __init__(self, llm: LlamaServerManager, settings: Settings) -> None:
        self.llm = llm
        self.settings = settings

    def analyze(
        self, transcript: str, *, when: datetime | None = None
    ) -> AnalysisResult:
        transcript = (transcript or "").strip()
        if not transcript:
            return AnalysisResult(
                title="Untitled entry",
                entry_text="",
                raw_transcript="",
                source="rules",
                warning="empty transcript",
            )
        moment = when or datetime.now()
        user_prompt = (
            f"Local date and time: {moment.strftime('%A, %d %B %Y, %H:%M')}\n"
            f"Raw transcript:\n\"\"\"\n{transcript}\n\"\"\""
        )
        try:
            raw = self.llm.chat(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
                max_tokens=1400,
            )
            data = parse_analysis_json(raw)
            return _build_result(data, transcript, source="llm")
        except (ModelError, ModelNotConfigured, ValueError, KeyError) as exc:
            return self._rules(transcript, warning=str(exc))
        except Exception as exc:  # noqa: BLE001 - never lose the transcript
            return self._rules(transcript, warning=f"analysis failed: {exc}")

    # -- fallback ------------------------------------------------------
    def _rules(self, transcript: str, *, warning: str | None) -> AnalysisResult:
        text = tidy_text(transcript)
        title = _title_from(text)
        return AnalysisResult(
            title=title,
            entry_text=text,
            raw_transcript=transcript,
            mood=None,
            mood_confidence=None,
            summary=_first_sentences(text, 1),
            emotions=[],
            events=[],
            people=[],
            thoughts=[],
            memories=[
                MemoryCandidate(
                    kind="daily",
                    text=text[:600],
                    confidence=0.9,
                )
            ]
            if text
            else [],
            followups=[],
            source="rules",
            warning=warning,
        )


def parse_analysis_json(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("model did not return a JSON object")
    data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("model returned JSON that is not an object")
    return data


def _build_result(data: dict, transcript: str, *, source: str) -> AnalysisResult:
    entry = _clean_str(data.get("entry")) or tidy_text(transcript)
    title = _clean_str(data.get("title")) or _title_from(entry)
    if len(title) > 90:
        title = title[:87].rstrip() + "..."

    mood = _clean_str(data.get("mood"))
    if mood and mood.lower() in {"null", "none", "n/a", "unknown"}:
        mood = None
    mood_confidence = _clamp(data.get("mood_confidence"))
    if mood is None:
        mood_confidence = None

    emotions: list[Emotion] = []
    for item in _as_list(data.get("emotions")):
        if not isinstance(item, dict):
            continue
        label = _clean_str(item.get("label"))
        if not label:
            continue
        emotions.append(
            Emotion(
                label=label,
                intensity=_clamp(item.get("intensity")),
                confidence=_clamp(item.get("confidence")),
            )
        )

    people: list[PersonMention] = []
    for item in _as_list(data.get("people")):
        if isinstance(item, str):
            name, context = item, None
        elif isinstance(item, dict):
            name = _clean_str(item.get("name"))
            context = _clean_str(item.get("context"))
        else:
            continue
        if name:
            people.append(PersonMention(name=name, context=context))

    memories: list[MemoryCandidate] = []
    for item in _as_list(data.get("memories")):
        if not isinstance(item, dict):
            continue
        text = _clean_str(item.get("text"))
        if not text:
            continue
        kind = _clean_str(item.get("kind")) or "daily"
        if kind not in {"daily", "longterm", "episodic"}:
            kind = "daily"
        confidence = _clamp(item.get("confidence"))
        memories.append(
            MemoryCandidate(
                kind=kind,
                text=text,
                confidence=0.5 if confidence is None else confidence,
            )
        )

    return AnalysisResult(
        title=title,
        entry_text=entry,
        raw_transcript=transcript,
        mood=mood,
        mood_confidence=mood_confidence,
        summary=_clean_str(data.get("summary")),
        emotions=emotions,
        events=[s for s in (_clean_str(x) for x in _as_list(data.get("events"))) if s],
        people=people,
        thoughts=[s for s in (_clean_str(x) for x in _as_list(data.get("thoughts"))) if s],
        memories=memories,
        followups=[
            s for s in (_clean_str(x) for x in _as_list(data.get("followups"))) if s
        ],
        source=source,
    )


def _as_list(value: Any) -> list:
    return value if isinstance(value, list) else []


def _clean_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    value = " ".join(value.split()).strip()
    return value or None


def _clamp(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:  # NaN
        return None
    return max(0.0, min(1.0, number))


def tidy_text(text: str) -> str:
    """Conservative cleanup used when no LLM is available.

    Only whitespace, sentence capitalisation and terminal punctuation change;
    wording and word order are untouched.
    """
    text = " ".join((text or "").split())
    if not text:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    fixed = []
    for sentence in sentences:
        if sentence:
            fixed.append(sentence[0].upper() + sentence[1:])
    result = " ".join(fixed)
    if result and result[-1] not in ".!?":
        result += "."
    return result


def _title_from(text: str) -> str:
    words = re.findall(r"\S+", text)
    if not words:
        return "Untitled entry"
    title = " ".join(words[:7])
    title = title.rstrip(".,!?;:")
    return title[:90] or "Untitled entry"


def _first_sentences(text: str, count: int) -> str | None:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    if not parts:
        return None
    return " ".join(parts[:count])[:400]
