<div align="center">

# 🤖 site2bot

**Turn any website into a local AI chatbot. One command. No API keys.**

[![PyPI](https://img.shields.io/pypi/v/site2bot)](https://pypi.org/project/site2bot/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

```bash
pip install site2bot
site2bot docs.python.org
```

That's it. Your browser opens a chatbot that answers questions about the site, running **100% on your machine**.

<!-- TODO: add demo GIF here -->

</div>

---


## Architecture

![architecture](docs/assets/architecture.png)

*Interactive/exportable version: [`docs/assets/architecture.html`](docs/assets/architecture.html).*

## Why?

Every "chat with your data" tool wants an OpenAI key, a cloud vector database, and your data on someone else's server. site2bot wants none of that:

- 🔑 **No API keys**, uses [Ollama](https://ollama.com) for generation, local embeddings for search
- 🏠 **Fully local**, your crawled data never leaves your machine
- 🗃️ **No vector database**, for one website, plain numpy is instant. Zero infra.
- 🧱 **No LangChain**, ~600 lines of readable Python you can actually understand
- 🛡️ **Grounded answers only**, refuses to answer when the site doesn't contain the answer, instead of hallucinating

## Quickstart

**1. Install Ollama** (one-time): [ollama.com/download](https://ollama.com/download), then:

```bash
ollama pull llama3.2
```

**2. Install site2bot:**

```bash
pip install site2bot
```

**3. Point it at a website:**

```bash
site2bot https://docs.astral.sh/uv/
```

site2bot crawls the site (politely, same-domain only), builds a local search index, and opens a chat UI at `http://localhost:7860`. The index is cached in `~/.site2bot/`, the second launch is instant.

## Usage

```bash
site2bot <url> [options]

Options:
  --pages N        Max pages to crawl (default: 30)
  --model NAME     Ollama model (default: llama3.2)
  --backend openai Use any OpenAI-compatible API instead of Ollama
  --k N            Chunks retrieved per question (default: 4)
  --no-ui          Chat in the terminal instead of the browser
  --port N         Web UI port (default: 7860)
  --share          Create a temporary public link
  --reindex        Force re-crawl and re-index
```

### Examples

```bash
# Chat with your company's docs in the terminal
site2bot docs.mycompany.com --no-ui

# Bigger site, more thorough crawl
site2bot https://fastapi.tiangolo.com --pages 100

# Use OpenAI (or any compatible API: Groq, Together, vLLM, llama.cpp server…)
export OPENAI_API_KEY=sk-...
site2bot example.com --backend openai --model gpt-4o-mini

# Groq via OpenAI-compatible endpoint
export OPENAI_BASE_URL=https://api.groq.com/openai/v1
export OPENAI_API_KEY=gsk_...
site2bot example.com --backend openai --model llama-3.3-70b-versatile
```

### 🎤 Voice input (optional)

```bash
pip install "site2bot[voice]"
```

Adds a microphone to the web UI, speak your question, [faster-whisper](https://github.com/SYSTRAN/faster-whisper) transcribes it locally.

## How it works

```
 URL ──▶ Crawler ──▶ Chunker ──▶ Embeddings ──▶ numpy index (~/.site2bot/)
              (BFS, same-domain)   (MiniLM, local)        │
                                                          ▼
 You ──▶ question ──▶ top-k cosine search ──▶ grounded prompt ──▶ Ollama ──▶ answer + sources
```

1. **Crawl**, polite BFS over the domain, strips nav/footer/script noise, keeps headings + paragraphs
2. **Chunk**, recursive splitting with overlap, source URL kept per chunk
3. **Embed**, `all-MiniLM-L6-v2` locally (~90 MB, downloads once)
4. **Search**, cosine similarity in numpy; a website is small, you don't need Pinecone
5. **Generate**, retrieved chunks + chat history → guardrailed prompt → local LLM, streamed
6. **Refuse**, if no chunk scores above the relevance threshold, it says it doesn't know

## FAQ

**Does it work offline?** Yes, after the first run (embedding model + Ollama model are cached).

**How big a site can it handle?** Thousands of pages are fine, numpy search over 50k chunks is still milliseconds. Crank `--pages`.

**Does it respect websites?** Same-domain only, 0.5 s delay between requests, identifies itself with a clear User-Agent, skips binary files.

**Why not LangChain/LlamaIndex?** For this job they add hundreds of dependencies and deprecation churn. The whole pipeline is ~600 lines here, read it.

## Contributing

PRs welcome. Good first issues: `robots.txt` support, sitemap.xml discovery, PDF ingestion, more embedding models.

```bash
git clone https://github.com/tkarim45/site2bot
cd site2bot
pip install -e ".[dev]"
pytest
```

## License

[MIT](LICENSE)
