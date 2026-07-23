#!/usr/bin/env python3
"""
main.py - Interactive CLI for the Document Q&A Bot.

Usage:
    python src/main.py                  # Interactive mode
    python src/main.py --reindex        # Force re-index then start
    python src/main.py --no-rerank      # Skip cross-encoder reranking (faster, less accurate)
    python src/main.py --no-memory      # Treat every question independently (no follow-ups)
    python src/main.py --k 6            # Retrieve top-6 chunks instead of the default
    python src/main.py --web            # Start with web search augmentation enabled

In-session commands: 'quit' to exit, 'clear' to reset memory, 'web' to toggle web
search augmentation on/off mid-conversation.
"""

import argparse
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")
sys.path.insert(0, str(Path(__file__).parent))

from ingest import run_indexing, load_all_chunks
from retrieval import HybridRetriever
from query import answer_question, filter_cited_sources, TOP_K, _active_backend
from memory import ConversationMemory

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.live import Live
    RICH = True
    console = Console()
except ImportError:
    RICH = False


def print_header(backend: str, top_k: int, rerank: bool, memory_on: bool, web_on: bool):
    if RICH:
        console.print()
        console.print(Panel.fit(
            "[bold cyan]Document Q&A Bot[/bold cyan]\n"
            "[dim]Hybrid RAG (dense + BM25 + rerank) | LangChain + ChromaDB[/dim]",
            border_style="cyan"
        ))
        console.print(
            f"[dim]LLM: {backend or 'none configured'} | top-k: {top_k} | "
            f"rerank: {'on' if rerank else 'off'} | memory: {'on' if memory_on else 'off'} | "
            f"web: {'on' if web_on else 'off'}[/dim]"
        )
        console.print(
            "[dim]Type your question and press Enter. "
            "'quit' to exit, 'clear' to reset memory, 'web' to toggle web search.[/dim]\n"
        )
    else:
        print("\n" + "=" * 60)
        print("  Document Q&A Bot  |  Hybrid RAG (dense + BM25 + rerank)")
        print("=" * 60)
        print(f"LLM: {backend or 'none configured'} | top-k: {top_k} | "
              f"rerank: {'on' if rerank else 'off'} | memory: {'on' if memory_on else 'off'} | "
              f"web: {'on' if web_on else 'off'}")
        print("Type 'quit' to exit, 'clear' to reset memory, 'web' to toggle web search.\n")


def print_sources_and_chunks(citations, chunks, web_used):
    if RICH:
        if citations:
            label = "Sources (incl. web)" if web_used else "Sources"
            console.print(f"\n[bold yellow]{label}:[/bold yellow]")
            for c in citations:
                console.print(f"  [yellow]•[/yellow] {c}")
        console.print("\n[bold blue]Retrieved Chunks:[/bold blue]")
        for i, chunk in enumerate(chunks):
            src = chunk.metadata.get("source_file", "unknown")
            pg = chunk.metadata.get("page", "")
            pg_str = f" | page {int(pg) + 1}" if pg != "" else ""
            snippet = chunk.page_content[:180].replace("\n", " ").strip()
            console.print(f"  [blue][{i + 1}][/blue] [dim]{src}{pg_str}[/dim]")
            console.print(f"      [italic]{snippet}...[/italic]")
        console.print()
    else:
        print("\nSources:")
        for c in citations:
            print(f"  - {c}")
        print()


def ask_streaming(retriever, query, memory, k, use_web):
    result = answer_question(retriever, query, k=k, memory=memory, stream=True, use_web=use_web)
    chunks = result["chunks"]

    if use_web:
        note = "searching the web..." if RICH else "(searching the web...)"
        if RICH:
            console.print(f"[dim]{note}[/dim]")

    full_answer = ""
    if RICH:
        console.print()
        with Live(Panel("", title="[green]Answer[/green]", border_style="green"), refresh_per_second=12) as live:
            for piece in result["stream"]:
                full_answer += piece
                live.update(Panel(full_answer, title="[green]Answer[/green]", border_style="green"))
    else:
        print("\nAnswer:")
        for piece in result["stream"]:
            full_answer += piece
            print(piece, end="", flush=True)
        print()

    citations = filter_cited_sources(full_answer, result["citations"])
    if memory is not None:
        memory.add(query, full_answer)

    print_sources_and_chunks(citations, chunks, result.get("web_used", False))


def interactive_loop(retriever, k: int, memory_on: bool, web_on: bool):
    backend = _active_backend()
    memory = ConversationMemory() if memory_on else None
    print_header(backend, k, retriever.rerank_enabled, memory_on, web_on)

    while True:
        try:
            if RICH:
                console.print("[bold cyan]You:[/bold cyan] ", end="")
                query = input().strip()
            else:
                query = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not query:
            continue
        if query.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break
        if query.lower() == "clear" and memory is not None:
            memory.clear()
            print("Conversation memory cleared.\n")
            continue
        if query.lower() == "web":
            web_on = not web_on
            status = "enabled" if web_on else "disabled"
            print(f"Web search augmentation {status}.\n")
            continue

        ask_streaming(retriever, query, memory, k, web_on)


def main():
    parser = argparse.ArgumentParser(description="Document Q&A Bot")
    parser.add_argument("--reindex", "--force", action="store_true", dest="reindex",
                         help="Force re-index documents before starting")
    parser.add_argument("--no-rerank", action="store_true", help="Skip cross-encoder reranking")
    parser.add_argument("--no-memory", action="store_true", help="Disable conversational follow-ups")
    parser.add_argument("--k", type=int, default=TOP_K, help="Number of chunks to retrieve per query")
    parser.add_argument("--web", action="store_true", help="Start with web search augmentation enabled")
    args = parser.parse_args()

    if _active_backend() is None:
        print(
            "\nWARNING: No LLM available.\n"
            "For fully offline use: install Ollama (https://ollama.com), run "
            "`ollama pull llama3.2`, then have it running - no API key needed.\n"
            "Otherwise add GROQ_API_KEY (free), ANTHROPIC_API_KEY, OPENAI_API_KEY, "
            "or GOOGLE_API_KEY to your .env file.\n"
        )

    vectorstore = run_indexing(force=args.reindex)
    all_chunks = load_all_chunks(vectorstore)
    retriever = HybridRetriever(vectorstore, all_chunks, rerank=not args.no_rerank)

    interactive_loop(retriever, k=args.k, memory_on=not args.no_memory, web_on=args.web)


if __name__ == "__main__":
    main()