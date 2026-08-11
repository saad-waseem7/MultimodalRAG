# RAG Study Assistant

A Retrieval-Augmented Generation assistant that can answer questions about a coding textbook, a novel, or a manga/comic — including exact page/line lookups, whole-book summaries, follow-up questions that need conversation context, and dialogue extraction from image-only manga PDFs.

Built on top of a FastAPI backend, a vanilla JS/HTML frontend, ChromaDB for vector storage, local HuggingFace embeddings, and Gemini (via `langchain-google-genai`) for generation and vision OCR.

## What it does

The starter version of this project could do basic semantic search over a PDF, but broke down on four things:

- **Exact locations.** Asking "what does page 34 say?" would fail because page numbers only lived in chunk metadata, not in the text the embedding model actually saw.
- **Whole-book questions.** "Summarize the entire book" only ever pulled back a fixed 30 chunks — nowhere near enough to cover a real book.
- **Memory.** Every message was sent in isolation, so a follow-up like "what did I just ask?" had nothing to go on.
- **Manga/comics.** These are effectively pages of images. The PDF text layer is empty, so there was nothing to embed at all.

This version fixes all four.

> **Note:** This project is still under active development. Core functionality works and is tested against real documents, but some edge cases (dense multi-column layouts, unusual manga art styles, very large books) are still being ironed out.

### Precise page and line lookups

Every page's text gets a `[Source: PDF Viewer Page N]` marker injected before it's chunked and embedded, so semantic search can actually surface page mentions. On top of that, a full raw-text index is kept per page outside the vector store. When a question matches a `page X` (optionally `line Y`) pattern, the answer comes straight from that exact page/line rather than depending on the vector search finding the right chunk — this is deliberately deterministic, not just "more likely to work."

### Whole-book summaries without a giant `k`

Questions that look global ("summarize the book," "what's the best problem in it," etc.) are detected and routed differently: the whole stored book is pulled from Chroma, split into bounded batches, summarized batch by batch, and then combined into one final answer. This avoids ever having to stuff an entire book into a single prompt, and comes with rate-limit backoff and delays between calls so it doesn't blow through a free-tier quota on a big document.

### Conversation memory

The frontend now keeps a running history per assistant mode (coding / novel / manga stay separate, so switching tabs doesn't mix contexts) and sends it with every request. The backend threads that history into the prompt so follow-up questions actually have something to refer back to.

### Manga/comic dialogue extraction

Manga PDFs are page-images, so there's no text to extract with a normal PDF loader. Each page is rasterized and sent to Gemini's vision model with a prompt asking it to transcribe only the dialogue/narration in reading order. This runs sequentially with a short delay between pages and a page cap, both configurable, so a large volume doesn't hammer the API in one upload.

Each of the three modes (coding / novel / manga) also gets its own Chroma collection, so uploading a second book never mixes into the first.

## Project structure

```
backend/
  main.py            FastAPI app, request/response models, static file serving
  rag_engine.py       Ingestion, chunking, retrieval, prompting, OCR — all the actual logic
  requirements.txt
  .env                Your Gemini key (not committed)
frontend/
  index.html
  app.js               Chat UI logic, mode switching, per-mode history
  style.css
```

## Setup

1. Create and activate a virtual environment inside `backend/`, then:

   ```bash
   pip install -r requirements.txt
   ```

2. Create `backend/.env`:

   ```
   GEMINI_API_KEY=your_key_here
   ```

   That's the only required value. Everything else below has a sensible default.

3. Run it:

   ```bash
   python main.py
   ```

4. Open `http://localhost:8000`.

## Configuration

All optional, set in `backend/.env` if you want to change them:

| Variable | Default | What it controls |
|---|---|---|
| `GEMINI_MODEL` | `gemini-3.5-flash` | Which Gemini model handles generation and vision |
| `LOCAL_RETRIEVER_K` | `12` | Chunks pulled for a normal (non-global) question |
| `MAX_HISTORY_TURNS` | `6` | How many past messages get included in the prompt |
| `GLOBAL_BATCH_CHAR_SIZE` | `12000` | Size of each batch when summarizing a whole book |
| `MAX_GLOBAL_BATCHES` | `25` | Hard cap on batches for a global question |
| `GLOBAL_BATCH_DELAY_SECONDS` | `1.0` | Delay between batch calls, for rate limiting |
| `MAX_MANGA_PAGES` | `60` | Max pages OCR'd per manga upload |
| `MANGA_PAGE_DELAY_SECONDS` | `1.5` | Delay between manga page OCR calls |

## Usage

Pick a mode (Coding Textbook / Novel / Manga), upload the matching PDF, and start asking questions. A few things worth trying:

- A specific location: *"what does page 45 say?"* or *"what does page 34 line 5 say?"*
- Something that needs the whole book: *"summarize the entire book"*
- A follow-up that depends on earlier context: ask something, then *"what did I just ask you?"*
- For manga: upload the PDF under Manga mode, then ask about a character's dialogue.

## Known limitations

- Line-level precision depends on how PyMuPDF's text layer breaks lines, which doesn't always match the visual layout 1:1 for justified or multi-column text — it's solid on straightforward prose, less so on dense technical layouts.
- Manga OCR quality is only as good as Gemini's vision model on the specific art/font style of the volume — worth spot-checking against your actual comic before relying on it.
- Global summaries are based on however many batches fit under `MAX_GLOBAL_BATCHES`; for very large books the answer will note if it only covered part of the text.
- Free-tier Gemini rate limits can still be hit on large documents even with the batching and backoff in place — if that happens, slow things down via the env vars above.