import base64
import json
import os
import re
import time

import pymupdf
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# ---------------------------------------------------------------------------
# Config (all overridable via .env so nothing here is hardcoded to one book)
# ---------------------------------------------------------------------------
DB_DIR = "./chroma_db"
os.makedirs(DB_DIR, exist_ok=True)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
LOCAL_RETRIEVER_K = int(os.getenv("LOCAL_RETRIEVER_K", "12"))
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "6"))
GLOBAL_BATCH_CHAR_SIZE = int(os.getenv("GLOBAL_BATCH_CHAR_SIZE", "12000"))
MAX_GLOBAL_BATCHES = int(os.getenv("MAX_GLOBAL_BATCHES", "25"))
GLOBAL_BATCH_DELAY_SECONDS = float(os.getenv("GLOBAL_BATCH_DELAY_SECONDS", "1.0"))
MAX_MANGA_PAGES = int(os.getenv("MAX_MANGA_PAGES", "60"))
MANGA_PAGE_DELAY_SECONDS = float(os.getenv("MANGA_PAGE_DELAY_SECONDS", "1.5"))

# Local, CPU-only embeddings (unchanged from starter)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
llm = None
if _api_key:
    llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, google_api_key=_api_key)
else:
    print(
        "[WARN] No GEMINI_API_KEY / GOOGLE_API_KEY found in backend/.env. "
        "The API will start but every /api/chat and manga upload call will fail."
    )


# ---------------------------------------------------------------------------
# Small infra helpers
# ---------------------------------------------------------------------------
def _invoke_with_retry(
    fn, *args, max_retries: int = 5, base_delay: float = 2.0, **kwargs
):
    """Retries Gemini calls with exponential backoff on rate-limit/quota errors.
    Anything else (bad prompt, auth failure) is raised immediately since retrying
    won't fix it and would just burn quota."""
    last_err = None
    for attempt in range(max_retries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            last_err = e
            msg = str(e).lower()
            if any(
                tok in msg
                for tok in (
                    "429",
                    "rate",
                    "quota",
                    "resource_exhausted",
                    "unavailable",
                    "503",
                )
            ):
                delay = base_delay * (2**attempt)
                print(
                    f"[RATE LIMIT] retrying in {delay:.1f}s (attempt {attempt + 1}/{max_retries}): {e}"
                )
                time.sleep(delay)
                continue
            raise
    raise last_err


def _extract_text_content(content) -> str:
    """Gemini's 'thinking' models (gemini-3.5-flash, etc.) can return .content
    as a list of content blocks (reasoning + text) instead of a plain string.
    Normalize to a string in every case so callers never leak a list/dict out
    to the API response, where it would silently break the frontend's
    marked.js renderer (which requires a string)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                # Keep actual text blocks, skip 'thinking'/reasoning blocks.
                if block.get("type") in (None, "text") and "text" in block:
                    parts.append(block["text"])
        return "".join(parts)
    return str(content)


def _llm_text(prompt) -> str:
    result = _invoke_with_retry(llm.invoke, prompt)
    raw = result.content if hasattr(result, "content") else result
    return _extract_text_content(raw)


def _collection_name(book_type: str) -> str:
    # Each mode gets its own Chroma collection so coding/novel/manga never mix.
    return f"book_{book_type}"


def _get_vector_db(book_type: str) -> Chroma:
    return Chroma(
        persist_directory=DB_DIR,
        embedding_function=embeddings,
        collection_name=_collection_name(book_type),
    )


def _page_map_path(book_type: str) -> str:
    return os.path.join(DB_DIR, f"{book_type}_pages.json")


def _save_page_map(book_type: str, page_texts: dict) -> None:
    with open(_page_map_path(book_type), "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in page_texts.items()}, f)


def _load_page_map(book_type: str) -> dict:
    path = _page_map_path(book_type)
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _format_history(history: list) -> str:
    if not history:
        return ""
    trimmed = history[-MAX_HISTORY_TURNS:]
    lines = ["Conversation so far:"]
    for turn in trimmed:
        role = "User" if turn.get("role") == "user" else "Assistant"
        content = str(turn.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines) if len(lines) > 1 else ""


# ---------------------------------------------------------------------------
# Bug 1: page-text extraction (text PDFs) + manga vision extraction
# ---------------------------------------------------------------------------
def _extract_pdf_page_texts(file_path: str) -> dict:
    """Returns {1-indexed page number: raw page text} using PyMuPDF's text layer."""
    loader = PyMuPDFLoader(file_path)
    raw_docs = loader.load()
    page_texts = {}
    for i, d in enumerate(raw_docs):
        page_num = d.metadata.get("page", i) + 1  # PyMuPDFLoader pages are 0-indexed
        page_texts[page_num] = d.page_content
    return page_texts


def _extract_manga_page_texts(file_path: str) -> dict:
    """Bug 4: manga/comic PDFs are page-images. PyMuPDF's text layer is empty for
    them, so we rasterize each page and send it to Gemini's vision endpoint to
    transcribe dialogue/narration. Sequential + rate-limited on purpose (see
    MANGA_PAGE_DELAY_SECONDS / MAX_MANGA_PAGES) so a big volume doesn't blow a
    free-tier quota in one upload."""
    if llm is None:
        raise RuntimeError(
            "LLM not initialized. Set GEMINI_API_KEY in backend/.env before uploading manga."
        )

    doc = pymupdf.open(file_path)
    total_pages = len(doc)
    pages_to_process = min(total_pages, MAX_MANGA_PAGES)
    if pages_to_process < total_pages:
        print(
            f"[WARN] Manga has {total_pages} pages; only processing the first "
            f"{pages_to_process} to respect API rate limits (set MAX_MANGA_PAGES to change)."
        )

    vision_prompt = (
        "This is a page from a manga/comic book. Transcribe ONLY the dialogue and "
        "narration text visible in the speech bubbles and caption boxes, in natural "
        "reading order. Do not describe the artwork. Do not invent or guess dialogue "
        "that isn't legible. If there is no legible text on the page, respond with "
        "exactly: NO_TEXT_FOUND"
    )

    page_texts = {}
    for i in range(pages_to_process):
        page = doc[i]
        pix = page.get_pixmap(dpi=150)
        img_b64 = base64.b64encode(pix.tobytes("png")).decode("utf-8")
        message = HumanMessage(
            content=[
                {"type": "text", "text": vision_prompt},
                {"type": "image_url", "image_url": f"data:image/png;base64,{img_b64}"},
            ]
        )
        try:
            text = _llm_text([message]).strip()
        except Exception as e:
            text = ""
            print(f"[WARN] Manga OCR failed on page {i + 1}: {e}")
        if text and "NO_TEXT_FOUND" not in text:
            page_texts[i + 1] = text
        time.sleep(MANGA_PAGE_DELAY_SECONDS)

    doc.close()
    return page_texts


def process_and_store_document(file_path: str, book_type: str = "coding") -> str:
    """Loads a document (or OCRs a manga PDF), injects absolute page markers into
    the text (Bug 1), persists a raw per-page index for exact line lookups
    (Bug 1, precision), chunks it, and stores it in a book_type-scoped Chroma
    collection so different uploads never mix."""
    if book_type == "manga":
        page_texts = _extract_manga_page_texts(file_path)
        if not page_texts:
            return (
                "Warning: no legible dialogue was extracted from this manga PDF. "
                "It may be blank, extremely low-resolution, or the OCR model "
                "couldn't read it. Nothing was stored."
            )
    else:
        page_texts = _extract_pdf_page_texts(file_path)

    _save_page_map(book_type, page_texts)

    # Bug 1: inject the absolute page location directly into page_content so it
    # survives embedding and semantic search can "see" it, not just metadata.
    docs = [
        Document(
            page_content=f"[Source: PDF Viewer Page {page_num}]\n{text}",
            metadata={"page": page_num, "book_type": book_type, "source": file_path},
        )
        for page_num, text in sorted(page_texts.items())
        if text.strip()
    ]

    if not docs:
        return "Warning: no extractable text was found in this document. Nothing was stored."

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = text_splitter.split_documents(docs)

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR,
        collection_name=_collection_name(book_type),
    )
    return f"Success: stored {len(chunks)} chunks from {len(docs)} pages as '{book_type}' knowledge base."


# ---------------------------------------------------------------------------
# Bug 1 (query side): deterministic exact page/line lookup
# ---------------------------------------------------------------------------
_PAGE_LINE_RE = re.compile(r"page\s+(\d+)(?:[^\d]{0,20}line\s+(\d+))?", re.IGNORECASE)


def _extract_page_line(question: str):
    m = _PAGE_LINE_RE.search(question)
    if not m:
        return None, None
    page = int(m.group(1))
    line = int(m.group(2)) if m.group(2) else None
    return page, line


def _answer_precise_location(
    question: str, book_type: str, page_num: int, line_num, history: list
) -> str:
    page_map = _load_page_map(book_type)
    raw_text = page_map.get(str(page_num))
    if raw_text is None:
        return (
            f"I cannot find page {page_num} in the uploaded document. "
            f"Either it hasn't been uploaded yet, or the document has fewer pages."
        )

    history_block = _format_history(history)

    if line_num is not None:
        lines = raw_text.split("\n")
        idx = line_num - 1
        if idx < 0 or idx >= len(lines):
            return (
                f"Page {page_num} only has {len(lines)} extracted text lines, "
                f"so line {line_num} doesn't exist on it."
            )
        target_line = lines[idx]
        context_snippet = "\n".join(lines[max(0, idx - 1) : idx + 2])
        prompt = (
            f"{history_block}\n\n"
            f"Exact text of line {line_num} on page {page_num} of the document:\n"
            f'"{target_line}"\n\n'
            f"Surrounding lines for context:\n{context_snippet}\n\n"
            f"Question: {question}\n\n"
            f"Answer using ONLY the exact line text above. Quote it precisely."
        )
    else:
        prompt = (
            f"{history_block}\n\n"
            f"Full text of page {page_num} of the document:\n{raw_text}\n\n"
            f"Question: {question}\n\n"
            f"Answer based ONLY on this page's text above."
        )

    return _llm_text(prompt)


# ---------------------------------------------------------------------------
# Bug 2: global / whole-book questions via map-reduce (no giant k)
# ---------------------------------------------------------------------------
_GLOBAL_KEYWORDS = [
    "entire book",
    "whole book",
    "whole document",
    "entire document",
    "summarize the book",
    "summarize this book",
    "summary of the book",
    "throughout the book",
    "across the book",
    "whole novel",
    "entire novel",
    "full book",
    "summarize everything",
    "overall theme",
    "overall summary",
    "best problem in the book",
    "best exercise in the book",
]


def _is_global_question(question: str) -> bool:
    q = question.lower()
    return any(kw in q for kw in _GLOBAL_KEYWORDS)


def _answer_global_question(
    question: str, book_type: str, vector_db: Chroma, history: list
) -> str:
    raw = vector_db.get(include=["documents", "metadatas"])
    documents = raw.get("documents", [])
    if not documents:
        return "I cannot find the answer to this in the textbook. No document has been uploaded yet."

    metadatas = raw.get("metadatas", [])
    paired = sorted(
        zip(metadatas or [{}] * len(documents), documents),
        key=lambda x: (x[0] or {}).get("page", 0),
    )
    ordered_docs = [d for _, d in paired]

    # Batch chunks into ~GLOBAL_BATCH_CHAR_SIZE character groups instead of
    # cranking k to "all of it" in one call, to keep each Gemini call within
    # a safe context/token budget.
    batches, current, current_len = [], [], 0
    for d in ordered_docs:
        if current_len + len(d) > GLOBAL_BATCH_CHAR_SIZE and current:
            batches.append("\n\n".join(current))
            current, current_len = [], 0
        current.append(d)
        current_len += len(d)
    if current:
        batches.append("\n\n".join(current))

    truncated = len(batches) > MAX_GLOBAL_BATCHES
    if truncated:
        batches = batches[:MAX_GLOBAL_BATCHES]

    map_template = (
        "You are analyzing one section of a larger book to help answer a reader's question.\n"
        "Question: {question}\n\nSection text:\n{section}\n\n"
        "Extract only the information from this section relevant to the question, as concise "
        "bullet points. If nothing in this section is relevant, respond exactly: NOTHING_RELEVANT"
    )

    partial_summaries = []
    for i, batch in enumerate(batches):
        prompt = map_template.format(question=question, section=batch)
        try:
            text = _llm_text(prompt).strip()
        except Exception as e:
            text = ""
            print(f"[WARN] global map step failed on batch {i}: {e}")
        if text and "NOTHING_RELEVANT" not in text:
            partial_summaries.append(text)
        time.sleep(GLOBAL_BATCH_DELAY_SECONDS)

    if not partial_summaries:
        return "I cannot find the answer to this in the textbook."

    combined = "\n\n".join(partial_summaries)
    history_block = _format_history(history)
    truncation_note = (
        f" Note: this book is large, so the answer is based on the first {MAX_GLOBAL_BATCHES} "
        f"sections only and may not reflect the very end of the book."
        if truncated
        else ""
    )
    reduce_prompt = (
        f"{history_block}\n\n"
        "You are a helpful Interactive Study Tutor. Below are notes extracted from across the "
        "ENTIRE stored book, relevant to the reader's question.\n\n"
        f"Notes:\n{combined}\n\nQuestion: {question}\n\n"
        "Write a single, well-organized answer based on these notes and the conversation history "
        f"above, whichever is relevant.{truncation_note}\n\nAnswer:"
    )
    return _llm_text(reduce_prompt)


# ---------------------------------------------------------------------------
# Local (default) retrieval path
# ---------------------------------------------------------------------------
def _answer_local_question(question: str, vector_db: Chroma, history: list) -> str:
    retriever = vector_db.as_retriever(search_kwargs={"k": LOCAL_RETRIEVER_K})
    docs = retriever.invoke(question)
    context = "\n\n".join(d.page_content for d in docs)
    history_block = _format_history(history)

    prompt = (
        "You are a helpful Interactive Study Tutor. Answer the question using the textbook "
        "context below and the conversation history above, whichever is relevant -- a question "
        "may refer back to something already discussed even if it isn't in the freshly retrieved "
        "context. If neither the context nor the history contains the answer, say "
        '"I cannot find the answer to this in the textbook." Do not bring in outside knowledge '
        "or hallucinate.\n\n"
        f"{history_block}\n\nContext: {context}\n\nQuestion: {question}\n\nAnswer:"
    )
    return _llm_text(prompt)


# ---------------------------------------------------------------------------
# Entry point used by main.py
# ---------------------------------------------------------------------------
def query_rag_system(
    user_message: str, book_type: str = "coding", history: list = None
) -> str:
    if llm is None:
        return "ERROR: You must set GEMINI_API_KEY (or GOOGLE_API_KEY) in backend/.env first!"

    history = history or []
    vector_db = _get_vector_db(book_type)

    page_num, line_num = _extract_page_line(user_message)
    if page_num is not None:
        return _answer_precise_location(
            user_message, book_type, page_num, line_num, history
        )

    if _is_global_question(user_message):
        return _answer_global_question(user_message, book_type, vector_db, history)

    return _answer_local_question(user_message, vector_db, history)
