import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from langchain_core.documents import Document
from query import filter_cited_sources, format_context, build_prompt
from memory import ConversationMemory


def test_filter_cited_sources_keeps_only_referenced():
    citations = ["[1] a.txt", "[2] b.txt", "[3] c.txt"]
    answer = "The answer involves X [Source 1] and also Y [Source 3]."
    filtered = filter_cited_sources(answer, citations)
    assert filtered == ["[1] a.txt", "[3] c.txt"]


def test_filter_cited_sources_falls_back_when_no_citations_found():
    citations = ["[1] a.txt", "[2] b.txt"]
    answer = "I could not find a direct answer in the provided documents."
    assert filter_cited_sources(answer, citations) == citations


def test_format_context_respects_char_budget():
    chunks = [
        Document(page_content="x" * 2000, metadata={"source_file": "a.txt"}),
        Document(page_content="y" * 2000, metadata={"source_file": "b.txt"}),
    ]
    context, citations = format_context(chunks)
    assert len(citations) == 2
    assert len(context) < 5000  # well under the raw 4000 chars of content


def test_build_prompt_includes_history_only_when_present():
    no_history = build_prompt("What is X?", "some context")
    assert "RECENT CONVERSATION" not in no_history

    memory = ConversationMemory()
    memory.add("What is X?", "X is a thing.")
    with_history = build_prompt("What about Y?", "some context", memory=memory)
    assert "RECENT CONVERSATION" in with_history
    assert "X is a thing." in with_history
