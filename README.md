# Research Matching Chatbot

A terminal-based AI agent that connects students with faculty project guides,
and helps professors explore research trends and find collaborators — inspired
by tools like Elicit, Semantic Scholar, Connected Papers, and Research Rabbit.

## Features

- **Student Mode**: find matching faculty by topic (RAG search over a ChromaDB
  faculty database with match scores), get faculty details, iterate through
  matches ("show me another"), and get grounded project ideation.
- **Professor Mode**: live trend analysis (Tavily web search + Semantic
  Scholar citation data), internal faculty search, collaboration synergy
  analysis, and gap analysis (trending external topics vs. internal coverage).
- **Dynamic tone**: simple/guiding language in Student Mode, technical/
  citation-level depth in Professor Mode — handled by the LLM via mode-specific
  system prompts.
- **Confirmation-gated actions**: the agent always confirms with you before
  sending any summary email.
- Works entirely in the terminal, no UI required.

## Project structure

```
research_matching_chatbot/
├── main.py                  # CLI entry point
├── config.py                 # env var configuration
├── requirements.txt
├── .env.example               # copy to .env and fill in your keys
├── faculty_data/              # 12 mock faculty profiles (NLP, CV, IoT, cybersecurity, data mining, ML theory, HCI)
├── db/
│   ├── chroma_setup.py        # loads faculty_data/*.txt into a persistent ChromaDB collection
│   └── tfidf_embedder.py      # lightweight local TF-IDF embedding function (no external model download needed)
├── tools/
│   ├── chromadb_search.py     # chromadb_search + faculty_detail_lookup tools
│   ├── tavily_search.py       # tavily_web_search tool
│   ├── semantic_scholar.py    # semantic_scholar_search tool
│   └── email_tool.py          # send_summary_email tool (SMTP, with safe dry-run fallback)
└── agent/
    ├── prompts.py             # base + per-mode system prompts (tone adaptation lives here)
    ├── tool_registry.py        # binds tool schemas to their Python implementations
    └── router.py               # the Google Gemini conversation loop
```

## Setup

1. Install dependencies:

   ```bash
   pip install -r requirements.txt --break-system-packages
   ```

   (drop `--break-system-packages` if you're using a virtualenv, which is recommended)

2. Copy `.env.example` to `.env` and fill in your keys:

   On Windows PowerShell or CMD:
   ```powershell
   copy .env.example .env
   ```

   On macOS or Linux:
   ```bash
   cp .env.example .env
   ```

   - `GOOGLE_API_KEY` — **required**. The agent can't think or respond without it.
   - `GOOGLE_MODEL` — optional. Defaults to `gemini-2.5-flash`.
   - `TAVILY_API_KEY` — required for Professor Mode's trend analysis. Get one free at https://tavily.com.
   - `SEMANTIC_SCHOLAR_API_KEY` — optional. Semantic Scholar search works without a key but is rate-limited; a free key raises the limit. Get one at https://www.semanticscholar.org/product/api.
   - `SMTP_*` — optional. If left blank, `send_summary_email` runs in a safe DRY-RUN mode (it shows you the drafted email instead of sending it) so the app is fully usable without email configured.

3. Run it:

   ```bash
   python main.py
   ```

   On first run, it will automatically ingest the 12 mock faculty profiles from
   `faculty_data/` into a local persistent ChromaDB store at `db/chroma_store/`.
   You'll then be asked to choose **Student** or **Professor** mode.

## Notes on the embedding approach

Chroma's default embedding function downloads an ONNX MiniLM model from the
internet the first time it's used. In network-restricted environments that
download can fail. To keep this project dependency-light and network-independent,
`db/tfidf_embedder.py` implements a small TF-IDF-based embedding function fit
directly on the faculty corpus, persisted to `db/chroma_store/tfidf_vocab.json`.
This is more than sufficient for semantic matching over a small, topically
clustered document set like a faculty directory. If you'd like true sentence
embeddings instead (e.g. for a much larger faculty database), you can swap in
`chromadb.utils.embedding_functions.DefaultEmbeddingFunction()` or a
Google-compatible embedding API in `db/chroma_setup.py`.

## Extending

- **Add more faculty**: drop additional `.txt` files (same format as the
  existing ones — `Name:`, `Research Areas:`, `Contact:`, `Open Slots:` fields
  plus free-text bio/projects/publications) into `faculty_data/`, then delete
  `db/chroma_store/` to force a rebuild on next run.
- **Real faculty data**: replace the mock `.txt` files with scraped college
  website data in the same format, or write a scraper that outputs the same
  field structure.
- **Add tools**: define a `TOOL_SCHEMA` + `run()` function in `tools/`, then
  register it in `agent/tool_registry.py`.
