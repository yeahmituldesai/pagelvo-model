"""Reads a PDF the way a researcher does: sections, paragraphs, figures, tables, scanned pages.

read_pdf(path, figure_dir) -> {title, abstract, pages, chunks[], figures[]}
"""
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pymupdf

CAPTION = re.compile(
    r"^\s*(figure|fig|table|algorithm|scheme|chart|diagram|plate|listing)\s*\.?\s*"
    r"((?:[A-Z][.\-]?)?\d+(?:[.\-]\d+)*[a-z]?|[IVX]+)\b\s*(.*)", re.I | re.S)
NUMBERED = re.compile(r"^(?:chapter\s+)?(?:\d+(?:\.\d+)*|[IVX]+|[A-H])[.)]?\s+[A-Z]")
KNOWN_HEAD = re.compile(
    r"^(abstract|introduction|background|related work|method(s|ology)?|materials and methods|results?|discussion|"
    r"evaluation|experiments?|conclusions?|references|bibliography|acknowledge?ments?|appendix.*|summary)\.?$", re.I)
REFS = re.compile(r"^(?:\W|\d|[IVX]+\.)*\s*(references|bibliography|works cited|literature cited)\W*$", re.I)
CHUNK = 1100          # characters per text chunk
_ocr = None
OCR_THREADS = 4     # one thread per core in every worker of learn_files made parallel OCR four times slower


def limit_ocr_threads(n):
    global OCR_THREADS
    OCR_THREADS = n


def ocr_lines(png: bytes):
    """[(x0, y0, x1, y1, text)] in image pixels. Uses RapidOCR, which ships its models inside the pip package."""
    global _ocr
    if _ocr is None:
        try:
            from rapidocr import RapidOCR
            _ocr = RapidOCR(params={"Global.log_level": "critical", "Global.use_cls": False, "Rec.rec_batch_num": 1,
                                    "Det.limit_type": "max", "Det.limit_side_len": 1280,
                                    "EngineConfig.onnxruntime.intra_op_num_threads": OCR_THREADS})   # twice as fast, same text
        except ImportError:
            _ocr = False
    if not _ocr:
        return []
    r = _ocr(png)
    if r is None or r.boxes is None:
        return []
    return [(min(p[0] for p in b), min(p[1] for p in b), max(p[0] for p in b), max(p[1] for p in b), t)
            for b, t, s in zip(r.boxes, r.txts, r.scores) if s > 0.5]


def mend(s):
    """Undo what some PDF fonts do to words: they decode the letter pairs fi and fl as ® and ¯."""
    return re.sub(r"¯(?=[a-z]{2})", "fl", re.sub(r"®(?=[a-z])", "fi", s))


def _clean(s):
    s = mend(s).replace("\u00ad", "").replace("ﬁ", "fi").replace("ﬂ", "fl").replace("ﬀ", "ff").replace("ﬃ", "ffi").replace("ﬄ", "ffl")
    s = re.sub(r"[\x00-\x08\x0b-\x1f\ufffd]", " ", s)
    return re.sub(r"\s+", " ", re.sub(r"(\w)-\s*\n\s*([a-z])", r"\1\2", s)).strip()


def _split_columns(blocks):
    """MuPDF sometimes glues text from two columns into one block; cut it at the gap between them."""
    for b in blocks:
        groups = []
        for l in sorted(b.get("lines", []), key=lambda l: l["bbox"][0]):
            if groups and l["bbox"][0] < groups[-1][1] + 12:
                groups[-1][0].append(l)
                groups[-1][1] = max(groups[-1][1], l["bbox"][2])
            else:
                groups.append([[l], l["bbox"][2]])
        if len(groups) == 2 and min(len(g[0]) for g in groups) > 1:
            for lines, _ in groups:
                lines.sort(key=lambda l: l["bbox"][1])
                box = pymupdf.Rect(lines[0]["bbox"])
                for l in lines:
                    box |= l["bbox"]
                yield dict(lines=lines, bbox=box)
        else:
            yield b


def _unreadable(text):
    """True when a PDF's fonts decode to symbols, so the page looks fine but copies out as nonsense."""
    chars = [c for c in text if not c.isspace() and c not in ".·…_"]
    return len(chars) > 200 and sum(unicodedata.category(c)[0] in "LM" for c in chars) < len(chars) * .5


def _broken_spacing(doc):
    """Old TeX fonts decode as 'Dispatc hing': 'c h' split inside words is the tell-tale."""
    t = " ".join(doc[i].get_text() for i in range(1, min(len(doc), 9)))
    t = re.sub(r"\s+", " ", t)
    split, whole = len(re.findall(r"[a-z]c h[a-z]?", t)), len(re.findall(r"[a-z]ch", t))
    return split > 15 and split > whole * .5


def _blocks(page, force_ocr=False):
    """Text blocks with position, main font size and boldness; scanned or garbled pages go through OCR."""
    out = []
    for b in _split_columns(page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]):
        spans = [s for l in b.get("lines", []) for s in l["spans"] if s["text"].strip()]
        if not spans:
            continue
        # Lines drawn sideways (axis titles, arXiv stamps) never belong to body text.
        sideways = all(abs(l["dir"][1]) > 0.5 for l in b["lines"])
        text = "\n".join("".join(s["text"] for s in l["spans"]) for l in b["lines"])
        n = sum(len(s["text"]) for s in spans)
        size = Counter()
        for s in spans:
            size[round(s["size"] * 2) / 2] += len(s["text"])
        out.append(dict(box=pymupdf.Rect(b["bbox"]), raw=text, text=_clean(text), size=size.most_common(1)[0][0],
                        bold=sum(len(s["text"]) for s in spans if s["flags"] & 16 or "bold" in s["font"].lower()) > n * .6,
                        lines=len(b["lines"]), sideways=sideways))
    covered = sum(abs(pymupdf.Rect(i["bbox"]) & page.rect) for i in page.get_image_info())
    empty = sum(len(b["text"]) for b in out) < 80 and covered > abs(page.rect) * .4
    if empty or force_ocr or _unreadable(" ".join(b["text"] for b in out)):
        return _ocr_blocks(page) or out, True
    return out, False


def _ocr_blocks(page):
    zoom = 200 / 72
    lines = sorted(ocr_lines(page.get_pixmap(dpi=200).tobytes("png")), key=lambda l: (l[1], l[0]))
    out = []
    for x0, y0, x1, y1, t in lines:
        box, h = pymupdf.Rect(x0, y0, x1, y1) / zoom, (y1 - y0) / zoom
        for b in reversed(out[-6:]):      # join a line to the paragraph directly above it in the same column
            if 0 <= box.y0 - b["box"].y1 + h * .3 < h * .95 and min(box.x1, b["box"].x1) - max(box.x0, b["box"].x0) > .5 * min(box.width, b["box"].width):
                b["box"] |= box
                b["raw"] += "\n" + t
                b["lines"] += 1
                break
        else:
            out.append(dict(box=box, raw=t, size=round(h), bold=False, lines=1, sideways=False))
    for b in out:
        b["text"] = _clean(b["raw"])
    return out


def _reading_order(blocks, width):
    """Full-width blocks split the page into bands; inside a band read the left column, then the right."""
    mid, out, band = width / 2, [], []

    def flush():
        out.extend(sorted(band, key=lambda b: ((b["box"].x0 + b["box"].x1) / 2 > mid, b["box"].y0)))
        band.clear()
    two_col = sum(b["lines"] for b in blocks if b["box"].x1 < mid + 12) > 8 and sum(b["lines"] for b in blocks if b["box"].x0 > mid - 12) > 8
    if not two_col:
        return sorted(blocks, key=lambda b: (round(b["box"].y0), b["box"].x0))
    for b in sorted(blocks, key=lambda b: b["box"].y0):
        if b["box"].x0 < mid - 20 and b["box"].x1 > mid + 20:
            flush()
            out.append(b)
        else:
            band.append(b)
    flush()
    return out


def _caption(b):
    """('Figure', '3', text) when the block is a caption, None when it only talks about a figure."""
    m = CAPTION.match(b["raw"].strip())
    if not m:
        return None
    kind, num, rest = m.group(1).lower().rstrip("."), m.group(2), m.group(3).strip()
    kind = "Figure" if kind == "fig" else kind.capitalize()
    after = b["raw"].strip()[m.start(3):m.start(3) + 1] if rest else ""
    delim = re.match(r"^[:.\-–—|)]", rest) or not rest or b["bold"]
    if not delim and not (after.isupper() and b["lines"] < 8):
        return None
    if (num.isalpha() and not num.isupper()) or re.match(r"^(,|\)\s*[.,;a-z])", rest):
        return None
    return kind, num, _clean(re.sub(r"^[:.\-–—|)\s]+", "", rest))


def _graphics(page, prose, captions):
    """Merged boxes of everything drawn on the page, ignoring backgrounds and frames that sit behind prose."""
    area = abs(page.rect)
    rects = [pymupdf.Rect(i["bbox"]) & page.rect for i in page.get_image_info()]
    try:
        rects += [r & page.rect for r in page.cluster_drawings(x_tolerance=8, y_tolerance=8)]
    except Exception:
        pass
    def holds(r, boxes):
        return any(abs(p & r) > abs(p) * .6 for p in boxes)
    rects = [r for r in rects if r.width > 12 and r.height > 12 and abs(r) < area * .9 and not holds(r, prose)]
    merged = True
    while merged:
        merged = False
        for i, a in enumerate(rects):
            for j in range(len(rects) - 1, i, -1):
                if (a + (-10, -10, 10, 10)).intersects(rects[j]) and not holds(a | rects[j], prose + captions):
                    a |= rects.pop(j)
                    rects[i] = a
                    merged = True
    return rects


def _figure_region(cap, blocks, graphics, page, body):
    """The picture that belongs to a caption: look above for figures and below for tables, then the other side."""
    c = cap["box"]
    W = page.rect.width
    wide = c.width > W * .55 or (c.x0 < W / 2 - 20 < W / 2 + 20 < c.x1)
    if wide:
        col = (page.rect.x0 + 20, page.rect.x1 - 20)
    else:   # a short centred caption can belong to a one-column page, so trust the text width there
        one_col = sum(b["lines"] for b in blocks if b["box"].width > W * .55) > 6
        col = (20, W - 20) if one_col else ((20, W / 2 + 6) if (c.x0 + c.x1) / 2 < W / 2 else (W / 2 - 6, W - 20))

    def overlaps(r):
        return min(r.x1, col[1]) - max(r.x0, col[0]) > min(r.width, col[1] - col[0]) * .5

    def is_body(b):
        inside = any(abs(b["box"] & g) > abs(b["box"]) * .6 for g in graphics)
        return (not inside and not b["sideways"] and overlaps(b["box"]) and b is not cap and
                ((b["lines"] >= 3 and b["box"].width > (col[1] - col[0]) * .6 and abs(b["size"] - body) < 1.1) or b.get("cap") or b.get("head") or b.get("edge")))
    stops = [b["box"] for b in blocks if is_body(b)]
    top = max([s.y1 for s in stops if s.y1 <= c.y0 + 3], default=page.rect.y0 + 25)
    bottom = min([s.y0 for s in stops if s.y0 >= c.y1 - 3], default=page.rect.y1 - 25)
    above, below = pymupdf.Rect(col[0], top, col[1], c.y0), pymupdf.Rect(col[0], c.y1, col[1], bottom)
    sides = [below, above] if cap["cap"][0] == "Table" else [above, below]

    for g in graphics:          # caption printed inside the picture, as chart programs do
        if abs(g & c) > abs(c) * .8 and abs(g) > abs(c) * 4 and c.y1 < g.y0 + g.height * .35:
            return g

    def ink(side):
        parts = []
        for g in graphics:
            if overlaps(g):
                part = g & (side + (0, -4, 0, 4))
                if abs(part) > abs(g) * .7:     # mostly on this side: keep it whole, minus the caption
                    part = pymupdf.Rect(g.x0, g.y0 if side is above else max(g.y0, c.y1), g.x1, min(g.y1, c.y0) if side is above else g.y1)
                parts.append(part)
        return [g for g in parts if g.width > 15 and g.height > 12]
    for side in sides:
        found = ink(side)
        if found and sum(abs(g) for g in found) > 900:
            r = pymupdf.Rect(found[0])
            for g in found[1:]:
                r |= g
            for b in blocks:    # pull in axis labels and node text sitting next to the artwork
                if b is not cap and not b.get("cap") and not is_body(b) and b["box"].intersects(r + (-22, -16, 22, 16)) and abs(b["box"] & side) > abs(b["box"]) * .6:
                    r |= b["box"]
            return r
    for side in sides:          # no artwork at all: figure made of text (code, rules, plain tables)
        inner = [b["box"] for b in blocks if b is not cap and abs(b["box"] & side) > abs(b["box"]) * .8]
        if inner:
            r = pymupdf.Rect(inner[0])
            for b in inner[1:]:
                r |= b
            if r.height > 25:
                return r
    return above if above.height > 60 and cap.get("ocr") else None


def read_pdf(path, figure_dir):
    doc = pymupdf.open(path)
    if doc.needs_pass:
        raise ValueError("this PDF is password protected")
    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)

    pages, scanned, sizes, edges = [], 0, Counter(), Counter()
    broken = _broken_spacing(doc)
    for page in doc:
        blocks, is_scan = _blocks(page, broken)
        scanned += is_scan
        H = page.rect.height
        for b in blocks:
            b["ocr"] = is_scan
            b["edge_key"] = None
            if b["box"].y1 < H * .12 or b["box"].y0 > H * .88:      # running headers, footers, page numbers
                b["edge_key"] = re.sub(r"\d+", "#", b["text"].lower())[:60]
                edges[b["edge_key"]] += 1
            sizes[b["size"]] += len(b["text"])
        pages.append(blocks)
    if not sizes:
        raise ValueError("no readable text (scanned PDF without OCR? run: pip install rapidocr onnxruntime)")
    body = sizes.most_common(1)[0][0]

    chunks, figures, section, buf, paras = [], [], "", None, []

    def flush():
        nonlocal buf
        if buf and len(buf["text"]) > 40:
            chunks.append(buf)
        buf = None

    for page, blocks in zip(doc, pages):
        no = page.number + 1
        for b in blocks:
            k = b["edge_key"]
            b["edge"] = bool(k) and (edges[k] > 2 or re.fullmatch(r"[\W#ivx]*", k) is not None)
            b["cap"] = None if b["edge"] else _caption(b)
            t = b["text"]
            big = b["size"] > body + .9 or (b["bold"] and b["size"] >= body - .1)
            b["head"] = (not b["edge"] and not b["cap"] and b["lines"] <= 3 and 3 < len(t) < 110 and re.search(r"[A-Za-z]{3}", t) is not None
                         and not t.endswith((",", ";")) and ((big and not b["ocr"]) or bool(KNOWN_HEAD.match(t)) or (bool(NUMBERED.match(t)) and big)))
        prose = [b["box"] for b in blocks if not b["cap"] and b["lines"] >= 3 and len(b["text"]) > 150 and abs(b["size"] - body) < 1.6]
        graphics = _graphics(page, prose, [b["box"] for b in blocks if b["cap"]])
        taken = []
        for b in blocks:
            if not b["cap"]:
                continue
            region = _figure_region(b, blocks, graphics, page, body)
            if region is None or region.width < 30 or region.height < 15:
                continue
            taken.append(region)
            figures.append(_make_figure(page, region, b["cap"], blocks, figure_dir, len(figures)))
        for g in graphics:      # sizeable artwork nobody captioned
            if abs(g) > abs(page.rect) * .05 and g.width > 80 and g.height > 60 and not any(abs(g & t) > abs(g) * .3 for t in taken) \
                    and sum(abs(b["box"] & g) for b in blocks if len(b["text"]) > 40) < abs(g) * .4:
                taken.append(g)
                figures.append(_make_figure(page, g, ("Figure", "", ""), blocks, figure_dir, len(figures)))

        for b in _reading_order(blocks, page.rect.width):
            if b["edge"] or b["sideways"] or (not b["cap"] and any(abs(b["box"] & t) > abs(b["box"]) * .7 for t in taken)):
                continue
            t = b["text"]
            if b["head"]:
                flush()
                section = t
                continue
            if len(t) < 3 or b["cap"]:
                continue        # captions live with their figure
            paras.append((no, t))
            if REFS.match(section):
                continue        # reference lists match every query and answer none
            joins = buf and not re.search(r"[.!?:]['\")\]]?$", buf["text"])
            if buf and (len(buf["text"]) + len(t) > CHUNK * 1.25 or buf["page"] != no) and not (joins and len(buf["text"]) < CHUNK * 1.6):
                flush()
            if buf is None:
                buf = dict(page=no, page_end=no, section=section, text="")
            buf["text"] = (buf["text"] + (" " if joins else "\n") + t).strip()
            buf["page_end"] = no
            while len(buf["text"]) > CHUNK * 1.6:       # very long paragraph: cut at a sentence end
                cut = buf["text"].rfind(". ", 0, CHUNK) + 1 or CHUNK
                rest = buf["text"][cut:].strip()
                buf["text"], buf["page_end"] = buf["text"][:cut], buf["page"]
                flush()
                buf = dict(page=no, page_end=no, section=section, text=rest)
    flush()

    best = {}                   # a figure number is captioned once; keep the crop with the most to look at
    for f in figures:
        key = (f["kind"], f["number"]) if f["number"] else f["image"]
        if key not in best or f["area"] > best[key]["area"]:
            best[key] = f
    figures = list(best.values())

    for f in figures:           # what the authors themselves say about each figure
        if f["number"]:
            word = "fig(?:ure|s|ures)?" if f["kind"] == "Figure" else f["kind"].lower() + "s?"
            pat = re.compile(rf"\b{word}\.?\s*{re.escape(f['number'])}(?![\d])", re.I)
            f["mentions"] = [dict(page=p, text=s) for p, t in paras if abs(p - f["page"]) < 12
                             for s in _around(t, pat)][:4]

    title = _clean(doc.metadata.get("title") or "")
    first = [b for b in pages[0] if not b["sideways"] and re.search(r"[^\W\d_]{3}", b["text"]) and not re.match(r"arxiv:", b["text"], re.I)]
    front = re.sub(r"\W+", "", " ".join(b["text"] for b in first)).lower()
    if len(title) < 8 or re.sub(r"\W+", "", title).lower()[:25] not in front or re.search(r"\.(dvi|docx?|tex|pdf|ps|indd)\b|untitled|microsoft word|^\W*$", title, re.I) or " " not in title:
        if first:
            top = max(b["size"] for b in first)
            big = [b["text"] for b in first if b["size"] >= top - .6]
            title = re.split(r"\s+(?:\d\.? )?(?:Abstract|Introduction)\b", " ".join(big[:2]))[0][:160] if top > body + .9 else big[0].split(". ")[0][:160]
    abstract = next((c["text"] for c in chunks if re.match(r"abstract|summary", c["section"], re.I)), chunks[0]["text"] if chunks else "")
    title = re.sub(r"^[\W_]+|[\s∗*⋆†:]+$", "", title)
    return dict(title=title or Path(path).stem, abstract=abstract, pages=len(doc), scanned=scanned, chunks=chunks, figures=figures)


def _around(text, pat):
    """The sentence that mentions the figure plus the one after it."""
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z(\[])", text.replace("Fig. ", "Fig.\u00a0"))
    return [_clean(" ".join(sents[i:i + 2]))[:600] for i, s in enumerate(sents) if pat.search(s)][:2]


def _make_figure(page, region, cap, blocks, out, n):
    kind, num, text = cap
    r = (region + (-5, -5, 5, 5)) & page.rect
    dpi = max(90, min(220, int(1300 * 72 / max(r.width, r.height))))
    name = out / f"p{page.number + 1:03d}_{n:03d}.png"
    pix = page.get_pixmap(clip=r, dpi=dpi)
    pix.save(name)
    table = ""
    if kind == "Table":
        try:
            found = page.find_tables(clip=r).tables
            table = "\n\n".join(t.to_markdown() for t in found if t.row_count > 1 and t.col_count > 1)
        except Exception:
            pass
    words = [w[4] for w in page.get_text("words", clip=r, sort=True)]
    if len(words) < 4:          # picture without a text layer: read the labels off the pixels
        words = [l[4] for l in ocr_lines(name.read_bytes())]
    labels = _clean(" ".join(words))[:1800]
    return dict(area=round(abs(r)), page=page.number + 1, kind=kind, number=num, caption=text, image=str(name), labels=labels, table=table[:4000], mentions=[])


if __name__ == "__main__":
    import sys
    d = read_pdf(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "figures_test")
    print(f"{d['title']}\n{d['pages']} pages, {d['scanned']} scanned, {len(d['chunks'])} text chunks, {len(d['figures'])} figures")
    for f in d["figures"]:
        print(f"  p{f['page']} {f['kind']} {f['number']}: {f['caption'][:80]}  ({len(f['mentions'])} mentions)")
