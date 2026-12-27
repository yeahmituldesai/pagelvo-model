"""Apify web scraping connector for Pagelvo.

Reads APIFY_API_TOKEN (or APIFY_TOKEN) from environment variables or a local gitignored .env file.
Never hardcode or commit API tokens into tracked source files.
"""
import os
import re
from pathlib import Path

import requests

APIFY_BASE = "https://api.apify.com/v2"
DEFAULT_ACTOR = "apify~rag-web-browser"
CHUNK = 1100


def _load_dotenv(env_path=None):
    p = Path(env_path or Path(__file__).parent / ".env")
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip("\"'")
        if k and k not in os.environ:
            os.environ[k] = v


def get_apify_token():
    _load_dotenv()
    token = os.getenv("APIFY_API_TOKEN") or os.getenv("APIFY_TOKEN")
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("APIFY_API_TOKEN")
        except Exception:
            token = None
    return token


def _headers(token=None):
    tok = token or get_apify_token()
    if not tok:
        raise RuntimeError("APIFY_API_TOKEN is not set. Add it to .env locally or Kaggle Secrets.")
    return {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}


def verify_token():
    """Verify the Apify token and return non-sensitive account info."""
    r = requests.get(f"{APIFY_BASE}/users/me", headers=_headers(), timeout=15)
    r.raise_for_status()
    data = r.json().get("data", {})
    return dict(ok=True, username=data.get("username"), id=data.get("id"))


def chunk_markdown(text, size=CHUNK):
    """Split scraped markdown/text cleanly on paragraph or sentence boundaries."""
    text = re.sub(r"\n{3,}", "\n\n", (text or "").strip())
    if not text:
        return []
    chunks, buf = [], ""
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if buf and len(buf) + len(para) + 2 > size:
            chunks.append(buf)
            buf = para
        else:
            buf = (buf + "\n\n" + para).strip() if buf else para
        while len(buf) > int(size * 1.5):
            cut = buf.rfind(". ", 0, size) + 1 or size
            chunks.append(buf[:cut].strip())
            buf = buf[cut:].strip()
    if buf:
        chunks.append(buf)
    return chunks


def extract_pdf_links(text):
    return list(dict.fromkeys(re.findall(r"https?://[^\s)\"'>]+\.pdf(?:\?[^\s)\"'>]+)?", text or "", re.I)))


def scrape_web(query_or_url, max_results=3, actor=DEFAULT_ACTOR, timeout=180):
    """Search or scrape a URL via Apify RAG Web Browser -> list of {url, title, markdown, chunks, pdf_links}."""
    payload = {
        "query": query_or_url,
        "maxResults": max_results,
        "outputFormats": ["markdown"],
    }
    r = requests.post(
        f"{APIFY_BASE}/actors/{actor}/run-sync-get-dataset-items",
        headers=_headers(),
        json=payload,
        timeout=timeout,
    )
    r.raise_for_status()
    items = r.json()
    out = []
    for it in items:
        meta = it.get("metadata") or {}
        crawl = it.get("crawl") or {}
        url = meta.get("url") or it.get("url") or crawl.get("loadedUrl") or query_or_url
        title = meta.get("title") or it.get("title") or url
        md = it.get("markdown") or it.get("text") or meta.get("description") or ""
        if not md.strip():
            continue
        out.append(dict(
            url=url,
            title=str(title).strip()[:160],
            markdown=md,
            chunks=chunk_markdown(md),
            pdf_links=extract_pdf_links(md),
        ))
    return out
