"""site2bot CLI: crawl a site, build a local index, launch a chatbot."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from urllib.parse import urlparse

from rich.console import Console

from . import __version__, llm
from .chunker import chunk_pages
from .crawler import crawl
from .rag import RagChat
from .store import VectorStore

console = Console()

CACHE_ROOT = Path.home() / ".site2bot"


def _index_dir(url: str) -> Path:
    host = urlparse(url).netloc.replace(":", "_")
    return CACHE_ROOT / host


def build_index(url: str, max_pages: int, chunk_size: int) -> VectorStore:
    console.print(f"[bold cyan]Crawling[/] {url} (up to {max_pages} pages)…")

    def progress(page_url: str, done: int, total: int):
        console.print(f"  [{done}/{total}] {page_url}", style="dim")

    pages = crawl(url, max_pages=max_pages, on_page=progress)
    if not pages:
        console.print("[bold red]No crawlable text found at that URL.[/]")
        sys.exit(1)

    chunks = chunk_pages(pages, chunk_size=chunk_size)
    console.print(
        f"[bold cyan]Indexing[/] {len(chunks)} chunks from {len(pages)} pages "
        "(first run downloads a small embedding model)…"
    )
    store = VectorStore.build(chunks)
    store.save(_index_dir(url), source_url=url)
    console.print(f"[green]Index saved to[/] {_index_dir(url)}")
    return store


def terminal_chat(chat: RagChat, site_name: str) -> None:
    console.print(f"\n[bold]Chat with {site_name}[/] — type 'exit' to quit.\n")
    while True:
        try:
            question = console.input("[bold cyan]You:[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question or question.lower() in ("exit", "quit"):
            break
        console.print("[bold magenta]Bot:[/] ", end="")
        for piece in chat.ask(question):
            console.print(piece, end="", soft_wrap=True)
        console.print("\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="site2bot",
        description="Turn any website into a local AI chatbot. One command. No API keys.",
    )
    parser.add_argument("url", help="Website URL to crawl and chat with")
    parser.add_argument("--pages", type=int, default=30, help="Max pages to crawl (default: 30)")
    parser.add_argument("--chunk-size", type=int, default=800, help="Chunk size in characters")
    parser.add_argument("--model", default=llm.DEFAULT_MODEL, help="LLM model name")
    parser.add_argument(
        "--backend", choices=["ollama", "openai"], default="ollama",
        help="LLM backend (openai = any OpenAI-compatible API via OPENAI_BASE_URL)",
    )
    parser.add_argument("--k", type=int, default=4, help="Chunks retrieved per question")
    parser.add_argument("--port", type=int, default=7860, help="Web UI port")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link")
    parser.add_argument("--no-ui", action="store_true", help="Chat in the terminal instead")
    parser.add_argument("--reindex", action="store_true", help="Force re-crawl and re-index")
    parser.add_argument("--version", action="version", version=f"site2bot {__version__}")
    args = parser.parse_args()

    url = args.url if args.url.startswith(("http://", "https://")) else f"https://{args.url}"

    if error := llm.check_backend(args.model, args.backend):
        console.print(f"[bold red]LLM backend problem:[/]\n{error}")
        sys.exit(1)

    index_dir = _index_dir(url)
    if VectorStore.exists(index_dir) and not args.reindex:
        console.print(f"[green]Using cached index[/] at {index_dir} (use --reindex to rebuild)")
        store = VectorStore.load(index_dir)
    else:
        store = build_index(url, max_pages=args.pages, chunk_size=args.chunk_size)

    chat = RagChat(store, model=args.model, backend=args.backend, k=args.k)
    site_name = urlparse(url).netloc

    if args.no_ui:
        terminal_chat(chat, site_name)
    else:
        from .ui import launch

        launch(chat, site_name, port=args.port, share=args.share)


if __name__ == "__main__":
    main()
