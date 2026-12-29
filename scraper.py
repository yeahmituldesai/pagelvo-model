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


SKIP_HOSTS = (
    "linkedin.com", "facebook.com", "x.com", "twitter.com", "instagram.com", "tiktok.com",
    "youtube.com", "reddit.com", "scribd.com", "researchgate.net", "academia.edu", "coursehero.com",
)
SOCIAL_HOSTS = SKIP_HOSTS


def clean_paper_title(query):
    """Strip trailing year/tag like '(2016)' or '(2021/2022)' for cleaner paper search."""
    return re.sub(r"\s*\((?:19|20)\d{2}(?:/(?:19|20)\d{2})?\)\s*$", "", query).strip()


def _title_words(s):
    """Normalised title words, with the usual abbreviations written out so 'RLHF' equals its long form."""
    s = s.lower()
    for short, full in (("llms?", "large language models"), ("rlhf", "reinforcement learning from human feedback"), ("mcp", "model context protocol")):
        s = re.sub(rf"\b{short}\b", full, s)
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in re.findall(r"[a-z0-9]+", s)]


def same_title(query, title):
    """True when title is the paper asked for: the same words in the same order, optionally followed by a subtitle.

    Word overlap alone is not enough: 'The Security of Machine Learning' is not 'Security and Machine Learning in the Real World'.
    """
    q, t = _title_words(clean_paper_title(query)), _title_words(title)
    if not q or not t:
        return False
    head = _title_words(re.split(r":|\s[-–—]\s", title)[0])
    # A list may cut a title short: at its colon (HarmBench), or later when the query already has a colon of its own.
    return q == t or q == head or (":" in query and t[:len(q)] == q)


def title_matches(query, text, strict=False):
    """True when distinctive words from the paper title appear in text. strict compares two titles."""
    if strict:
        return same_title(query, text)
    stop = {"a", "an", "and", "the", "of", "in", "on", "to", "for", "with", "from", "by", "as", "at", "be", "can", "ai", "ml", "llm", "llms"}
    clean_q = clean_paper_title(query).lower()
    words = [w for w in re.findall(r"[a-z0-9]{3,}", clean_q) if w not in stop]
    if not words:
        words = re.findall(r"[a-z0-9]{3,}", clean_q)
    if not words:
        return True
    hay = (text or "").lower()
    hits = sum(w in hay for w in words)
    return hits >= max(1, min(len(words), round(len(words) * 0.6)))


def find_paper_pdfs(query, max_results=10):
    """Fast academic PDF discovery via arXiv API and OpenAlex before falling back to Apify."""
    import xml.etree.ElementTree as ET

    title = clean_paper_title(query)
    ym = re.search(r"\((19\d{2}|20\d{2})", query)
    year = int(ym.group(1)) if ym else None
    urls = []

    # 1. arXiv API (skipped for pre-1991 papers like Turing 1950)
    if year is None or year >= 1991:
        try:
            r = requests.get("https://export.arxiv.org/api/query", params={"search_query": f'ti:"{title}"', "max_results": max_results}, timeout=10)
            if r.ok:
                root = ET.fromstring(r.text)
                for e in root.findall("{http://www.w3.org/2005/Atom}entry"):
                    t = (e.findtext("{http://www.w3.org/2005/Atom}title") or "").strip().replace("\n", " ")
                    eid = (e.findtext("{http://www.w3.org/2005/Atom}id") or "").strip()
                    posted = int((e.findtext("{http://www.w3.org/2005/Atom}published") or "0")[:4])
                    year_ok = year is None or not posted or abs(posted - year) <= 2
                    if eid and year_ok and title_matches(query, t, strict=True):
                        urls.append(eid.replace("/abs/", "/pdf/") + ".pdf")
        except Exception:
            pass

    # 2. OpenAlex open-access PDF lookup
    if not urls:
        try:
            r = requests.get("https://api.openalex.org/works", params={"search": title, "per-page": 4}, timeout=10)
            if r.ok:
                for w in r.json().get("results", []):
                    wt = w.get("title") or ""
                    wy = w.get("publication_year")
                    pdf_u = (w.get("open_access") or {}).get("oa_url") or ((w.get("primary_location") or {}).get("pdf_url"))
                    year_ok = (year is None) or (wy is None) or abs(int(wy) - year) <= 2
                    if pdf_u and year_ok and title_matches(query, wt, strict=True):
                        urls.append(pdf_u)
        except Exception:
            pass

    return [u for u in dict.fromkeys(urls) if not any(h in u.lower() for h in SKIP_HOSTS)]


def extract_pdf_links(text, source_url=None):
    links = re.findall(r"https?://[^\s)\"'>]+\.pdf(?:\?[^\s)\"'>]+)?", text or "", re.I)
    for m in re.findall(r"https?://arxiv\.org/(?:abs|html|pdf)/([0-9]+\.[0-9]+(?:v\d+)?|[a-z-]+/[0-9]+)", f"{source_url or ''} {text or ''}", re.I):
        links.append(f"https://arxiv.org/pdf/{m}.pdf")
    if source_url and re.search(r"\.pdf(?:\?|$)", source_url, re.I):
        links.insert(0, source_url)
    return [u for u in dict.fromkeys(links) if not any(h in u.lower() for h in SOCIAL_HOSTS)]


def download_pdf(url, out_dir, timeout=45):
    """Download a PDF URL into out_dir if it is a valid PDF, returning its Path or None."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0 Pagelvo/1.0"}, timeout=timeout, allow_redirects=True)
        if not r.ok or b"%PDF" not in r.content[:32]:
            return None
        import hashlib
        dest = out_dir / (hashlib.sha256(url.encode("utf-8")).hexdigest()[:12] + ".pdf")
        if not dest.exists():
            dest.write_bytes(r.content)
        return dest
    except Exception:
        return None


def extract_paper_queries_from_pdf(pdf_path):
    """Read a PDF containing a list of research papers (URLs or titles) into search/download queries."""
    from collections import Counter
    import pymupdf

    doc = pymupdf.open(pdf_path)
    urls, lines = [], []
    sizes = Counter()
    for page in doc:
        for lnk in page.get_links():
            uri = (lnk.get("uri") or "").strip()
            if uri.startswith(("http://", "https://")):
                urls.append(uri)
        for block in page.get_text("dict").get("blocks", []):
            for line_obj in block.get("lines", []):
                spans = [s for s in line_obj.get("spans", []) if s["text"].strip()]
                if not spans:
                    continue
                txt = "".join(s["text"] for s in spans).strip()
                sz = round(max(s["size"] for s in spans), 1)
                sizes[sz] += len(txt)
                lines.append((sz, txt))
                urls.extend(re.findall(r"https?://[^\s)\"'>]+", txt))

    body_sz = sizes.most_common(1)[0][0] if sizes else 12.0
    marker = r"^\s*(?:\[\d+\]|\d+[.)]|[-*•])\s*"
    titles = []
    for sz, raw in lines:
        if sz > body_sz + 1.5:
            continue
        line = re.sub(marker, "", raw).strip()
        if not line or line.startswith("http") or len(line) > 220 or re.search(r"\b(timeline|table of contents)\b", line, re.I):
            continue
        # A numbered or bulleted line is an entry even when the title is one word, like "30. HarmBench (2024)".
        if len(re.findall(r"[A-Za-z]{2,}", line)) >= (1 if re.match(marker, raw) else 3):
            titles.append(line)
    return list(dict.fromkeys(urls + titles))


def extract_queries_from_text(text_path):
    """Read a .txt/.md/.csv reading list into (domain_or_none, query) pairs.

    Supports optional '[domain]' section headers or 'domain | title_or_url' lines.
    """
    marker = r"^\s*(?:\[\d+\]|\d+[.)]|[-*•])\s*"
    current_domain = None
    out, seen = [], set()
    for raw in Path(text_path).read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        hdr = re.match(r"^\[([A-Za-z0-9_ -]{2,50})\]$", line)
        if hdr:
            current_domain = re.sub(r"\s+", "_", hdr.group(1).strip().lower())
            continue
        line = re.sub(marker, "", line).strip()
        dom, query = current_domain, line
        if "|" in line and not line.startswith(("http://", "https://")):
            left, right = [x.strip() for x in line.split("|", 1)]
            if left and right and len(left.split()) <= 4:
                dom = re.sub(r"\s+", "_", left.lower())
                query = right
        if query and query.lower() not in seen:
            seen.add(query.lower())
            out.append((dom, query))
    return out


def extract_reading_list(path):
    """Extract (domain_or_none, query) pairs from either a PDF or a text/markdown/CSV list."""
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        return [(None, q) for q in extract_paper_queries_from_pdf(p)]
    return extract_queries_from_text(p)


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
            pdf_links=extract_pdf_links(md, source_url=url),
        ))
    return out


def extract_year(text, url="", fallback=None):
    """Infer publication year (1945..current_year+1) from arXiv URLs/IDs, front-page text, or fallback."""
    import datetime
    max_y = datetime.date.today().year + 1
    arxiv = re.search(r"arxiv\.org/(?:abs|pdf|html)/(\d{2})\d{2}\.\d+|arXiv:(\d{2})\d{2}\.\d+", f"{url} {text or ''}", re.I)
    if arxiv:
        yy = int(arxiv.group(1) or arxiv.group(2))
        return (2000 + yy) if yy <= 35 else (1900 + yy)
    pub = re.search(
        r"(?:published|accepted|conference|proceedings|copyright|©|submitted|updated|preprint|volume|vol\.|iclr|neurips|nips|icml|acl|emnlp|cvpr|aaai|usenix|mind)\W{0,25}\b(19[4-9]\d|20[0-2]\d)\b",
        text or "",
        re.I,
    )
    if pub and int(pub.group(1)) <= max_y:
        return int(pub.group(1))
    years = [int(y) for y in re.findall(r"\b(19[4-9]\d|20[0-2]\d)\b", (text or "")[:3000]) if int(y) <= max_y]
    if years:
        return max(years)
    return fallback


def fetch_live_sector(sector, max_papers=4, max_news=3):
    """Fetch recent papers (arXiv + OpenAlex) and modern AI news (Apify, when configured) for a sector."""
    import datetime
    import xml.etree.ElementTree as ET

    sector_q = clean_paper_title(sector)
    current_year = datetime.date.today().year
    papers, news, seen = [], [], set()

    # 1. Recent arXiv papers sorted by submission date
    if max_papers > 0:
        try:
            r = requests.get(
                "https://export.arxiv.org/api/query",
                params={
                    "search_query": f'all:"{sector_q}"' if " " in sector_q else f"all:{sector_q}",
                    "sortBy": "submittedDate",
                    "sortOrder": "descending",
                    "max_results": max(6, max_papers * 2),
                },
                timeout=12,
            )
            if r.ok:
                root = ET.fromstring(r.text)
                ns = "{http://www.w3.org/2005/Atom}"
                for e in root.findall(f"{ns}entry"):
                    title = re.sub(r"\s+", " ", (e.findtext(f"{ns}title") or "")).strip()
                    eid = (e.findtext(f"{ns}id") or "").strip()
                    summary = re.sub(r"\s+", " ", (e.findtext(f"{ns}summary") or "")).strip()
                    published = (e.findtext(f"{ns}published") or "")[:10]
                    year = int(published[:4]) if published[:4].isdigit() else extract_year(summary, eid, current_year)
                    if not title or not eid or title.lower() in seen:
                        continue
                    seen.add(title.lower())
                    papers.append(dict(
                        title=title[:180],
                        url=eid,
                        pdf_url=eid.replace("/abs/", "/pdf/") + ".pdf",
                        summary=summary,
                        published_at=published or str(year),
                        published_year=year,
                        source_type="live_paper",
                    ))
                    if len(papers) >= max_papers:
                        break
        except Exception:
            pass

    # 2. Supplement with OpenAlex recent works
    if len(papers) < max_papers:
        try:
            r = requests.get(
                "https://api.openalex.org/works",
                params={"search": sector_q, "sort": "publication_date:desc", "per-page": max(5, max_papers * 2)},
                timeout=12,
            )
            if r.ok:
                for w in r.json().get("results", []):
                    title = (w.get("title") or "").strip()
                    if not title or title.lower() in seen:
                        continue
                    year = w.get("publication_year") or current_year
                    pub_date = w.get("publication_date") or str(year)
                    pdf_u = (w.get("open_access") or {}).get("oa_url") or ((w.get("primary_location") or {}).get("pdf_url"))
                    url = w.get("id") or pdf_u or ""
                    if not pdf_u and not url:
                        continue
                    seen.add(title.lower())
                    papers.append(dict(
                        title=title[:180],
                        url=url,
                        pdf_url=pdf_u,
                        summary="",
                        published_at=pub_date,
                        published_year=int(year),
                        source_type="live_paper",
                    ))
                    if len(papers) >= max_papers:
                        break
        except Exception:
            pass

    # 3. Modern AI news / lab releases via Apify when configured
    if max_news > 0 and get_apify_token():
        try:
            pages = scrape_web(f"{sector_q} AI research developments breakthroughs {current_year}", max_results=max_news + 3)
            for p in pages:
                if any(h in p["url"].lower() for h in SKIP_HOSTS):
                    continue
                if p["title"].lower() in seen or len(p["chunks"]) < 1:
                    continue
                seen.add(p["title"].lower())
                year = extract_year(p["markdown"][:2000], p["url"], current_year)
                news.append(dict(
                    title=p["title"][:180],
                    url=p["url"],
                    chunks=p["chunks"],
                    pdf_links=p["pdf_links"],
                    published_at=str(datetime.date.today()),
                    published_year=year,
                    source_type="live_news",
                ))
                if len(news) >= max_news:
                    break
        except Exception:
            pass

    return dict(sector=sector_q, papers=papers, news=news)
