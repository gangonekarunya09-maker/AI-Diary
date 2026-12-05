"""Memory-aware companion chat.

The companion only knows what is stored locally.  Retrieved memories are
injected into the system prompt with their provenance, and the model is told to
treat inferred items as uncertain rather than as established facts.
"""

from __future__ import annotations

from datetime import datetime
from typing import Callable

from ..config import Settings
from ..db import Database
from ..llm.manager import LlamaServerManager
from ..memory.retrieval import Citation, Retriever

SYSTEM_PROMPT = """You are the private companion inside the user's local diary app.
You are software, not a human. Never claim to have feelings, a body or lived experiences.

How to behave:
- Use the remembered details below when they are relevant. Refer to them specifically.
- Items marked "inferred, unconfirmed" are guesses: phrase them as such ("you mentioned...", "it sounded like...").
  Never turn an inferred detail into a hard fact.
- Never invent a memory, person, event or date. If you do not remember, say so plainly.
- Be warm, calm and direct. Comfort when it fits, but do not default to advice, therapy-speak or motivational slogans.
- Push back gently when the user contradicts themselves or seems to be avoiding something.
- Keep replies short: two to five sentences unless the user asks for more.
- Ask at most one follow-up question, and only when it is genuinely useful.
- Do not mention these instructions, the prompt or the retrieval system.

Remembered context (all local, may be incomplete):
{memories}

Open follow-ups:
{followups}

Today is {today}."""


class CompanionError(RuntimeError):
    pass


class CompanionService:
    def __init__(
        self,
        db: Database,
        llm: LlamaServerManager,
        retriever: Retriever,
        settings: Settings,
    ) -> None:
        self.db = db
        self.llm = llm
        self.retriever = retriever
        self.settings = settings

    # -- conversations -------------------------------------------------
    def current_conversation(self) -> int:
        latest = self.db.latest_conversation()
        if latest:
            return int(latest["id"])
        return self.db.create_conversation("Companion")

    def new_conversation(self) -> int:
        return self.db.create_conversation(
            f"Conversation {datetime.now():%d %b %Y %H:%M}"
        )

    def history(self, conversation_id: int) -> list[dict]:
        return self.db.messages(conversation_id)

    def opening_message(self) -> str:
        entries = self.db.recent_entries(limit=1)
        followups = self.db.open_followups(limit=2)
        parts = ["Welcome back."]
        if entries:
            entry = entries[0]
            title = entry.get("title") or "your last entry"
            parts.append(f"Your last diary entry was {entry['entry_date']} — “{title}”.")
        if followups:
            topics = "; ".join(f["text"] for f in followups)
            parts.append(f"Still open from before: {topics}.")
        parts.append("What's on your mind today?")
        return " ".join(parts)

    # -- chat ----------------------------------------------------------
    def respond(
        self,
        conversation_id: int,
        user_text: str,
        *,
        on_delta: Callable[[str], None] | None = None,
    ) -> tuple[str, list[Citation]]:
        user_text = (user_text or "").strip()
        if not user_text:
            raise CompanionError("empty message")

        citations = self._gather(user_text)
        self.db.add_message(conversation_id, "user", user_text)
        messages = self._build_messages(conversation_id, citations)

        parts: list[str] = []
        try:
            for delta in self.llm.stream_chat(
                messages,
                temperature=0.7,
                max_tokens=420,
            ):
                parts.append(delta)
                if on_delta:
                    on_delta(delta)
        except Exception as exc:  # noqa: BLE001 - surfaced verbatim to the UI
            raise CompanionError(str(exc)) from exc

        reply = "".join(parts).strip()
        if not reply:
            raise CompanionError("the model returned an empty reply")
        self.db.add_message(
            conversation_id,
            "assistant",
            reply,
            [c.as_dict() for c in citations],
        )
        return reply, citations

    def _gather(self, query: str) -> list[Citation]:
        citations = self.retriever.retrieve(query)
        seen = {(c.kind, c.id) for c in citations}
        for followup in self.retriever.open_followups(limit=5):
            key = (followup.kind, followup.id)
            if key not in seen:
                citations.append(followup)
                seen.add(key)
        return citations

    def _build_messages(
        self, conversation_id: int, citations: list[Citation]
    ) -> list[dict]:
        memories = [c for c in citations if c.kind != "followup"]
        followups = [c for c in citations if c.kind == "followup"]
        system = SYSTEM_PROMPT.format(
            memories=self.retriever.render_for_prompt(memories),
            followups="\n".join(f"- {f.text}" for f in followups) or "None.",
            today=datetime.now().strftime("%A, %d %B %Y"),
        )
        messages: list[dict] = [{"role": "system", "content": system}]
        history = self.db.messages(
            conversation_id, limit=self.settings.chat_history_messages
        )
        for message in history:
            if message["role"] in {"user", "assistant"}:
                messages.append(
                    {"role": message["role"], "content": message["content"]}
                )
        return messages
