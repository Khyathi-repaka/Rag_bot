"""
memory.py - Lightweight conversational memory.

Keeps the last few Q&A turns so the bot can handle follow-up questions like
"what about its downsides?" by rewriting them into standalone queries before
retrieval, and by giving the LLM the recent conversation as extra context.
"""

from dataclasses import dataclass, field
from typing import Callable, List


@dataclass
class Turn:
    question: str
    answer: str


@dataclass
class ConversationMemory:
    max_turns: int = 5
    turns: List[Turn] = field(default_factory=list)

    def add(self, question: str, answer: str) -> None:
        self.turns.append(Turn(question, answer))
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns:]

    def history_text(self) -> str:
        if not self.turns:
            return ""
        return "\n\n".join(f"User: {t.question}\nAssistant: {t.answer}" for t in self.turns)

    def condense_query(self, new_question: str, generate_fn: Callable[[str], str]) -> str:
        """
        Rewrite a follow-up question into a standalone question using the recent
        conversation, so retrieval isn't operating on an ambiguous fragment like
        "what about performance?". Falls back to the original question on any error,
        or if there's no history yet.
        """
        if not self.turns:
            return new_question

        prompt = f"""Given the conversation history below, rewrite the follow-up question \
into a standalone question that includes all necessary context from the history. \
If the follow-up is already standalone, return it unchanged. \
Reply with ONLY the rewritten question and nothing else.

HISTORY:
{self.history_text()}

FOLLOW-UP QUESTION: {new_question}

STANDALONE QUESTION:"""
        try:
            rewritten = generate_fn(prompt).strip().strip('"').strip()
            return rewritten or new_question
        except Exception:
            return new_question

    def clear(self) -> None:
        self.turns = []
