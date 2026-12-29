"""The memory and the reasoning: starts as a minimal seed knowing only its identity (Pagelvo,
Built by Raithymon), purpose, and task skills; learns PDFs into a library, evaluates itself,
and gradually grows its parameters and neural architecture trained from scratch on Kaggle GPU T4.

    python brain.py learn  my_pdfs/          # sub-folder names become domains: my_pdfs/physics/x.pdf
    python brain.py study                    # PagelvoNet vision head analyses extracted diagrams
    python brain.py eval                     # run self-evaluation and update growth stage
    python brain.py ask    "How does ...?"
    python brain.py status
"""
import hashlib
import json
import os
import pickle
import random
import re
import shutil
import sqlite3
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import deep_research
import domain as dom
import explain
import llm_backend
import model as mdl
import scraper
from reader import limit_ocr_threads, read_pdf

NAME = "Pagelvo"
CREATOR = "Raithymon"
PURPOSE = (
    "Read and learn from uploaded PDFs (books, research papers, diagrams, and tables), "
    "organize documents into domains, evaluate accuracy, and answer questions strictly from learned sources with page citations."
)
SKILLS = [
    "Parse PDFs into structured sections, passages, tables, and cropped figures (with OCR for scans)",
    "Scrape web pages and articles via Apify (when APIFY_API_TOKEN is configured) into the library",
    "Study diagrams, charts, and schematics using Pagelvo's vision encoder and text captions",
    "Learn document domains from scratch and recognise the domain of new papers",
    "Retrieve relevant passages and figures by word and learned neural meaning, and answer with [n] page citations",
    "Fact-check answers against cited pages and evaluate retrieval and domain accuracy as the library grows",
]

HOME = Path(os.getenv("RESEARCH_HOME", Path(__file__).parent / "library"))
STOP = set("a an and are as at be been but by can could did do does for from had has have how i if in into is it its me more most not of on or "
           "our paper show shows so such than that the their them then there these they this to use used uses using was we were what when where which "
           "who why will with would you your about between each every also explain describe tell give find".split())
LOOKS = re.compile(r"\b(fig(ure)?s?|diagrams?|charts?|graphs?|plots?|tables?|schematics?|images?|pictures?|drawn|architecture|curves?)\b", re.I)
IDENTITY_RE = re.compile(
    r"\b(who (are|made|built|created) you|your name|pagelvo|raithymon|built by|made by|your purpose|"
    r"what (are|can) you|skills?|capabilities|growth|stage|parameters?|evaluate)\b",
    re.I,
)

DEEP_RE = re.compile(
    r"\b(deep\s+research|match\s+(?:chapters?|sections?)|compare\s+(?:chapters?|sections?|papers?|books?)\s+deeply|"
    r"form\s+(?:something\s+new|new\s+ideas?)|propose\s+(?:new\s+)?(?:ideas?|hypothes[ie]s))\b",
    re.I,
)
TIMELINE_RE = re.compile(
    r"\b(timeline|evolution|how (?:did|has) .{1,40} evolve|origin to today|from (?:when|where) .{1,30} to today|modern day|feasible in (?:the )?future)\b",
    re.I,
)
# Questions about Pagelvo itself. Narrower than IDENTITY_RE: these skip the library, whose passages would drown them out.
SELF_RE = re.compile(
    r"\b(who|what) are you\b|\bwho (made|built|created|designed|trained) (you|pagelvo)\b|\bwho am i talking to\b|"
    r"\byour (name|creator|maker|purpose|skills|capabilities|abilities)\b|\bintroduce yourself\b|\bwhat (can|do) you do\b|\bhow (can|do) you (help|work)\b|\bwhat can i ask\b|"
    r"^\W*(are you|help)\b[\w\s]{0,20}\W*$|\bwho is (pagelvo|raithymon)\b|"
    r"\bare you (?:qwen|alibaba|chatgpt|claude|gemini|openai|llama)\b|\bwhat (?:ai\s+|base\s+)?(?:model|assistant|llm|ai)\s+are\s+you\b",
    re.I,
)
# The network knows its name and its creator. What it can do for someone takes more than the one sentence it was taught.
NAME_RE = re.compile(r"\b(who|name|creator|maker)\b|^\W*are you\b", re.I)
HELLO_RE = re.compile(r"^\W*(hi|hey|hello|hiya|good (morning|afternoon|evening))( there| pagelvo)?\W*$", re.I)
THANKS_RE = re.compile(r"^\W*(thanks?( you)?( (so|very) much| a lot)?|thx|great|perfect|nice|cool)( pagelvo)?\W*$", re.I)


def estimate_neural_params(cfg, vocab_size=None):
    """Exact parameter count formula matching PagelvoNet for any architecture stage."""
    d = cfg["d_model"]
    v = vocab_size or cfg["vocab_cap"]
    mid = max(32, d // 2)
    vision = (3 * mid * 16 + mid) + (mid * d * 16 + d) + 64 * d
    emb = v * d + (cfg["max_len"] + 8) * d + 4 * d
    enc_blk = 2 * d + (4 * d * d) + 2 * d + (d * cfg["d_ff"] + cfg["d_ff"]) + (cfg["d_ff"] * d + d)
    dec_blk = 4 * d + (8 * d * d) + 2 * d + (d * cfg["d_ff"] + cfg["d_ff"]) + (cfg["d_ff"] * d + d)
    heads = (
        (2 * d + 2 * d)
        + (v * d)
        + (3 * d + 1)
        + (d * cfg["num_fig_types"] + cfg["num_fig_types"])
        + (d * 2 + 2)
        + (d + 1)
        + (d * cfg.get("num_rel_types", len(mdl.RELATION_TYPES)) + cfg.get("num_rel_types", len(mdl.RELATION_TYPES)))
        + (d + 1)
    )
    return vision + emb + cfg["n_enc"] * enc_blk + cfg["n_dec"] * dec_blk + heads


class NeuralBrain:
    """Local PyTorch runtime for Pagelvo's own from-scratch trained checkpoint (pagelvo_model.pt)."""

    def __init__(self, home):
        self.home = Path(home)
        self.ckpt_path = None
        self.engine = None
        self.embedder = "none"
        self.reload()

    def reload(self):
        self.ckpt_path = mdl.find_checkpoint(self.home)
        self.engine = None
        if self.ckpt_path and mdl.HAS_TORCH:
            try:
                self.engine = mdl.PagelvoEngine(self.ckpt_path)
            except (RuntimeError, KeyError) as e:
                if "state_dict" not in str(e):
                    raise
                print(f"Ignoring {self.ckpt_path}: it was trained with an older model.py. Retrain it with train.py.", file=sys.stderr)
        if self.engine:
            stage = self.engine.meta.get("stage", self.engine.model.cfg.get("stage", 0))
            self.embedder = f"pagelvo-s{stage}-p{self.engine.param_count()}"
        else:
            self.engine = None
            self.embedder = "none"

    def install_checkpoint(self, src_path):
        dst = self.home / "pagelvo_model.pt"
        if Path(src_path).resolve() != dst.resolve():
            shutil.copy2(src_path, dst)
        self.reload()
        return self.info()

    def can_chat(self):
        return self.engine is not None

    def can_study(self):
        """A Stage 0 checkpoint has never seen a figure: it calls every one a table and answers with its own name."""
        return self.can_chat() and (self.info()["stage"] or 0) >= 1

    def can_embed(self):
        return self.engine is not None

    def info(self):
        if not self.engine:
            return dict(
                loaded=False,
                torch_available=mdl.HAS_TORCH,
                checkpoint=str(self.ckpt_path) if self.ckpt_path else None,
                params=0,
                stage=None,
                vocab_size=0,
                d_model=0,
                layers=0,
                device="cpu",
            )
        cfg = self.engine.model.cfg
        return dict(
            loaded=True,
            torch_available=mdl.HAS_TORCH,
            checkpoint=str(self.ckpt_path),
            params=self.engine.param_count(),
            stage=self.engine.meta.get("stage", cfg.get("stage", 0)),
            vocab_size=self.engine.tokenizer.vocab_size,
            d_model=cfg["d_model"],
            layers=cfg["n_enc"],
            device=str(self.engine.device),
        )

    def embed(self, texts, query=False):
        if not self.engine:
            raise RuntimeError("No trained Pagelvo checkpoint loaded.")
        if query:
            texts = [f"Query: {t}" for t in texts]
        return self.engine.embed(texts)

    def generate(self, prompt, image_path=None, max_new_tokens=96):
        if not self.engine:
            raise RuntimeError("No trained Pagelvo checkpoint loaded.")
        return self.engine.generate(prompt, image_path=image_path, max_new_tokens=max_new_tokens)

    def closeness(self, question, texts):
        """How near each text is in meaning to the question, as the network sees it."""
        return (self.embed(texts) @ self.embed([question], query=True)[0]).tolist()

    def analyse_figure(self, prompt, image_path):
        if not self.engine:
            raise RuntimeError("No trained Pagelvo checkpoint loaded.")
        return self.engine.analyse_figure(prompt, image_path=image_path)


# ---------------------------------------------------------------- the library

def file_id(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def _tokens(s):
    return [w for w in re.findall(r"[^\W_]+", s.lower()) if w not in STOP and len(w) > 1]


class Library:
    def __init__(self, home=HOME):
        self.home = Path(home).resolve()
        self.home.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.home / "library.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            create table if not exists docs(id text primary key, file text, title text, abstract text, pages int, scanned int,
                domain text, taught int default 0, guess text, digest text, added real);
            create table if not exists items(id integer primary key, doc text, kind text, page int, page_end int, section text, text text, image text, meta text, vec blob, embedder text);
            create index if not exists items_doc on items(doc);
            create virtual table if not exists words using fts5(text, tokenize='porter unicode61');
            create table if not exists evals(id integer primary key, ts real, docs int, pages int, figures int, studied int,
                local_params int, neural_params int, stage int, stage_name text, d_model int, layers int, vocab_cap int,
                domain_acc real, retrieval_acc real, combined_score real);
        """)
        self.brain = NeuralBrain(self.home)
        self.llm = llm_backend.LocalLLM(self.home)
        self.domains = dom.DomainModel()
        self._vecs = None
        self._ensure_doc_metadata()
        deep_research.ensure_schema(self)
        self._follow_move()
        self.train_domains()

    def _ensure_doc_metadata(self):
        """Migrate docs table with publication year/type columns and backfill existing papers once."""
        cols = {r["name"] for r in self.rows("pragma table_info(docs)")}
        with self.lock, self.db:
            for col, typ in (("published_year", "int"), ("published_at", "text"), ("source_type", "text default 'paper'")):
                if col not in cols:
                    self.db.execute(f"alter table docs add column {col} {typ}")
        missing = self.rows("select id, file, title, abstract, added from docs where published_year is null")
        if missing:
            import datetime
            with self.lock, self.db:
                for d in missing:
                    p1 = self.rows("select section, text from items where doc=? and page<=2 and kind='text' order by id limit 6", d["id"])
                    front = " ".join(f"{x['section']} {x['text'][:700]}" for x in p1)
                    is_url = str(d["file"] or "").startswith(("http://", "https://"))
                    fallback = datetime.datetime.fromtimestamp(d["added"] or time.time()).year if is_url else None
                    yr = scraper.extract_year(f"{d['title']} {d['abstract']} {front}", d["file"] or "", fallback=fallback)
                    stype = "live_news" if is_url else "paper"
                    self.db.execute(
                        "update docs set published_year=?, published_at=coalesce(published_at, ?), source_type=coalesce(source_type, ?) where id=?",
                        (yr, str(yr) if yr else None, stype, d["id"]),
                    )

    def _follow_move(self):
        """Point the stored pictures at the right place when the folder was moved or renamed."""
        figs = self.rows("select id,doc,image,meta from items where kind='figure'")
        if figs and Path(figs[0]["image"]).parent.parent != self.home / "figures":
            with self.lock, self.db:
                for f in figs:
                    new = str(self.home / "figures" / f["doc"] / re.split(r"[\\/]", f["image"])[-1])
                    self.db.execute("update items set image=?, meta=? where id=?", (new, json.dumps(json.loads(f["meta"]) | {"image": new}, ensure_ascii=False), f["id"]))

    def rows(self, sql, *args):
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args)]

    # ---- learning

    def _add(self, doc, kind, page, page_end, section, text, image=None, meta=None):
        cur = self.db.execute("insert into items(doc,kind,page,page_end,section,text,image,meta) values(?,?,?,?,?,?,?,?)",
                              (doc, kind, page, page_end, section, text, image, json.dumps(meta or {}, ensure_ascii=False)))
        self.db.execute("insert into words(rowid,text) values(?,?)", (cur.lastrowid, f"{section} {text}"))
        self._vecs = None

    def learn(self, path, domain=None, parsed=None, source_type="paper", published_year=None, published_at=None):
        """Read one PDF into memory. Reading the same file twice changes nothing."""
        path = Path(path)
        doc = file_id(path)
        old = self.rows("select title from docs where id=?", doc)
        if old:
            if domain:
                self.teach_domain(doc, domain)
            return dict(id=doc, title=old[0]["title"], new=False)
        r = parsed or read_pdf(path, self.home / "figures" / doc)
        front = " ".join(c["text"][:600] for c in r["chunks"][:2])
        yr = published_year or scraper.extract_year(f"{r['title']} {r['abstract']} {front}", path.name)
        pub_at = published_at or (str(yr) if yr else None)
        with self.lock, self.db:
            self.db.execute(
                "insert into docs(id,file,title,abstract,pages,scanned,domain,taught,added,published_year,published_at,source_type) values(?,?,?,?,?,?,?,?,?,?,?,?)",
                (doc, path.name, r["title"], r["abstract"], r["pages"], r["scanned"], domain, int(bool(domain)), time.time(), yr, pub_at, source_type),
            )
            for c in r["chunks"]:
                self._add(doc, "text", c["page"], c["page_end"], c["section"], c["text"])
            for f in r["figures"]:
                self._add(doc, "figure", f["page"], f["page"], "", self._figure_text(f), f["image"], f)
        deep_research.study_sections(self, doc=doc)
        return dict(id=doc, title=r["title"], new=True, pages=r["pages"], figures=len(r["figures"]), scanned=r["scanned"], published_year=yr)

    def learn_web(self, query_or_url, domain=None, max_results=3, download_pdfs=False):
        """Scrape web pages or search results via Apify and store them into the library."""
        pages = scraper.scrape_web(query_or_url, max_results=max_results)
        added = []
        for p in pages:
            doc = hashlib.sha256(p["url"].encode("utf-8")).hexdigest()[:12]
            old = self.rows("select title from docs where id=?", doc)
            if old:
                if domain:
                    self.teach_domain(doc, domain)
                added.append(dict(id=doc, title=old[0]["title"], url=p["url"], new=False))
                continue
            chunks = p["chunks"] or [p["markdown"][:1100]]
            yr = scraper.extract_year(p["markdown"][:2000], p["url"])
            with self.lock, self.db:
                self.db.execute(
                    "insert into docs(id,file,title,abstract,pages,scanned,domain,taught,added,published_year,published_at,source_type) values(?,?,?,?,?,?,?,?,?,?,?,?)",
                    (doc, p["url"], p["title"], chunks[0], len(chunks), 0, domain, int(bool(domain)), time.time(), yr, str(yr) if yr else None, "live_news"),
                )
                for idx, ch in enumerate(chunks, 1):
                    self._add(doc, "text", idx, idx, p["url"], ch)
            deep_research.study_sections(self, doc=doc)
            pdfs_added = []
            if download_pdfs and p["pdf_links"]:
                pdf_dir = self.home / "web_pdfs"
                for link in p["pdf_links"][:3]:
                    fname = scraper.download_pdf(link, pdf_dir)
                    if fname:
                        res = self.learn(fname, domain=domain)
                        pdfs_added.append(res)
            added.append(dict(
                id=doc,
                title=p["title"],
                url=p["url"],
                new=True,
                chunks=len(chunks),
                pdf_links=p["pdf_links"],
                pdfs_learned=pdfs_added,
            ))
        self.index()
        self.train_domains()
        self.evaluate()
        return added

    def _try_learn_pdf_url(self, q, link, pdf_dir, domain, keep_pdf=True):
        """Download, parse, verify title match, learn into library.db, and optionally delete the PDF file."""
        fname = scraper.download_pdf(link, pdf_dir)
        if not fname:
            return None
        fig_dir = self.home / "figures" / file_id(fname)
        try:
            parsed = read_pdf(fname, fig_dir)
        except Exception:
            fname.unlink(missing_ok=True)
            shutil.rmtree(fig_dir, ignore_errors=True)
            return None
        front = f"{parsed['title']} {parsed['abstract']} " + " ".join(c["text"][:400] for c in parsed["chunks"][:2])
        if not q.startswith(("http://", "https://")) and not scraper.title_matches(q, front):
            fname.unlink(missing_ok=True)
            shutil.rmtree(fig_dir, ignore_errors=True)
            return None
        res = self.learn(fname, domain=domain, parsed=parsed)
        if not keep_pdf:
            fname.unlink(missing_ok=True)
        return res

    def research(self, target, domain=None, max_pdfs=5, keep_pdfs=True, tell=print):
        """End-to-end research skill: from a topic OR a reading list (.pdf/.txt/.md/.csv), fetch PDFs,
        scan text & cropped diagrams/flowcharts, study figures (when model is loaded), and evaluate.
        Set keep_pdfs=False to delete each raw PDF right after learning so disk stays clean.
        """
        target_path = Path(str(target))
        if target_path.is_file():
            entries = scraper.extract_reading_list(target_path)
            default_dom = domain or target_path.stem
            tell(f"Extracted {len(entries)} entries from {target_path.name}")
        else:
            entries = [(domain, str(target))]
            default_dom = domain
        paper_list = target_path.is_file()

        pdf_dir = self.home / "web_pdfs"
        web_docs, pdfs_learned, figures_extracted, missing = 0, 0, 0, []
        known = [d["title"] for d in self.rows("select title from docs")]
        has_apify = bool(scraper.get_apify_token())
        for item_dom, q in entries:
            if pdfs_learned >= max_pdfs:
                break
            if paper_list and any(scraper.same_title(q, t) for t in known):
                continue  # already learned: no download, no Apify credit
            use_dom = item_dom or default_dom
            direct_links = scraper.extract_pdf_links(q, source_url=q if q.startswith(("http://", "https://")) else None)
            if not direct_links and not q.startswith(("http://", "https://")):
                direct_links = scraper.find_paper_pdfs(q)

            got_pdf = False
            for link in direct_links:
                if pdfs_learned >= max_pdfs:
                    break
                res = self._try_learn_pdf_url(q, link, pdf_dir, use_dom, keep_pdf=keep_pdfs)
                if not res:
                    continue
                got_pdf = True
                if res.get("new"):
                    pdfs_learned += 1
                    figures_extracted += res.get("figures", 0)
                    known.append(res["title"])
                    tell(f"[PDF] {res['title'][:65]} ({res['pages']}p, {res['figures']} figures)")
                break
            if got_pdf:
                continue

            if not has_apify:
                if paper_list:
                    missing.append(q)
                    tell(f"[MISSING] No open PDF on arXiv/OpenAlex (Apify not configured): {q}")
                continue

            search_q = q if q.startswith(("http://", "https://")) else scraper.clean_paper_title(q)
            tell(f"[Apify] Searching: {search_q}")
            pages = scraper.scrape_web(search_q, max_results=3)
            pages.sort(key=lambda p: (
                not scraper.title_matches(q, f"{p['title']} {p['url']}"),
                any(h in p["url"].lower() for h in scraper.SOCIAL_HOSTS),
            ))
            for p in pages:
                if any(h in p["url"].lower() for h in scraper.SOCIAL_HOSTS):
                    continue
                for link in p["pdf_links"][:2]:
                    if pdfs_learned >= max_pdfs:
                        break
                    res = self._try_learn_pdf_url(q, link, pdf_dir, use_dom, keep_pdf=keep_pdfs)
                    if not res:
                        continue
                    got_pdf = True
                    if res.get("new"):
                        pdfs_learned += 1
                        figures_extracted += res.get("figures", 0)
                        known.append(res["title"])
                        tell(f"[PDF] {res['title'][:65]} ({res['pages']}p, {res['figures']} figures)")
                    break
                if got_pdf:
                    break
            if not got_pdf and paper_list:
                missing.append(q)  # a web page about a paper is not the paper
                tell(f"[MISSING] No open PDF found: {q}")
            elif not got_pdf:
                for p in pages:
                    if any(h in p["url"].lower() for h in scraper.SOCIAL_HOSTS):
                        continue
                    chunks = p["chunks"]
                    if len(chunks) >= 2 and scraper.title_matches(q, f"{p['title']} {chunks[0]}"):
                        doc = hashlib.sha256(p["url"].encode("utf-8")).hexdigest()[:12]
                        if not self.rows("select id from docs where id=?", doc):
                            with self.lock, self.db:
                                self.db.execute(
                                    "insert into docs(id,file,title,abstract,pages,scanned,domain,taught,added) values(?,?,?,?,?,?,?,?,?)",
                                    (doc, p["url"], p["title"], chunks[0], len(chunks), 0, use_dom, int(bool(use_dom)), time.time()),
                                )
                                for idx, ch in enumerate(chunks, 1):
                                    self._add(doc, "text", idx, idx, p["url"], ch)
                            web_docs += 1
                        break

        figures_studied = 0
        if self.brain.can_study():
            figures_studied = self.study(tell=lambda i, n, t: tell(f"[Study {i + 1}/{n}] {t}"))
        self.index()
        self.train_domains()
        growth = self.evaluate()
        return dict(
            queries=len(entries),
            web_docs=web_docs,
            pdfs_learned=pdfs_learned,
            figures_extracted=figures_extracted,
            figures_studied=figures_studied,
            missing=missing,
            growth=growth,
        )

    @staticmethod
    def _figure_text(f):
        a = f.get("analysis") or {}
        parts = [f"{f['kind']} {f['number']}: {f['caption']}".strip(" :"),
                 "The authors say: " + " ".join(m["text"] for m in f["mentions"]) if f["mentions"] else "",
                 f["table"] or ("Text inside the figure: " + f["labels"][:700] if f["labels"] else "")]
        if a:
            parts += [f"What it shows ({a['type']}): {a['summary']}"]
            if a.get("relations"):
                parts.append("; ".join(f"{r['from']} -> {r['to']}: {r['meaning']}" for r in a["relations"]))
            if a.get("findings"):
                parts.append(" ".join(a["findings"]))
        return "\n".join(p for p in parts if p)

    def study(self, limit=None, doc=None, tell=lambda i, n, t: None):
        """PagelvoNet's vision head studies every diagram not yet analysed."""
        if not self.brain.can_chat():
            raise RuntimeError("No trained Pagelvo checkpoint found (pagelvo_model.pt). Run make_dataset.py and train_on_kaggle.ipynb on Kaggle T4 first.")
        if not self.brain.can_study():
            raise RuntimeError("This checkpoint is Stage 0 and was never trained on figures. Grow it with train.py on a dataset with PDFs first.")
        todo = [r for r in self.rows("select i.id,i.image,i.meta,i.doc,d.title from items i join docs d on d.id=i.doc where kind='figure'" + (" and doc=?" if doc else ""), *([doc] if doc else []))
                if "analysis" not in json.loads(r["meta"])][:limit]
        for n, r in enumerate(todo):
            f = json.loads(r["meta"])
            tell(n, len(todo), f"{r['title'][:40]}: {f['kind']} {f['number']}")
            prompt = (
                f"This {f['kind'].lower()} is from \"{r['title']}\". Caption: {f['caption'] or 'none'}\n"
                f"Printed text: {f['labels'][:400] or 'none'}\nExplain what it shows."
            )
            f["analysis"] = self.brain.analyse_figure(prompt, f["image"])
            self._update_figure(r["id"], f)
        return len(todo)

    def _update_figure(self, item, f):
        with self.lock, self.db:
            text = self._figure_text(f)
            self.db.execute("update items set meta=?, text=?, vec=null where id=?", (json.dumps(f, ensure_ascii=False), text, item))
            self.db.execute("update words set text=? where rowid=?", (text, item))
            self._vecs = None

    def note(self, text, doc=None):
        """Teach it something in your own words: a correction, a definition, a result from your own experiment."""
        with self.lock, self.db:
            self._add(doc or "", "note", 0, 0, "Your note", text)

    def forget(self, doc):
        with self.lock, self.db:
            self.db.execute("delete from words where rowid in (select id from items where doc=?)", (doc,))
            self.db.execute("delete from items where doc=?", (doc,))
            self.db.execute("delete from section_notes where doc=?", (doc,))
            self.db.execute("delete from docs where id=?", (doc,))
            self._vecs = None

    # ---- domains

    def chunks(self, doc):
        return [r["text"] for r in self.rows("select text from items where doc=? and kind='text' order by id", doc)]

    def train_domains(self):
        taught = self.rows("select id,title,domain from docs where taught=1 order by id")
        unlabelled = self.rows("select id from docs where taught=0 order by id")
        saved = self.home / "domain_model.pkl"
        key = ([(d["id"], d["domain"]) for d in taught], [d["id"] for d in unlabelled])
        model = pickle.loads(saved.read_bytes()) if saved.exists() else None
        fresh = model is None or getattr(model, "key", None) != key
        if fresh:
            model = dom.DomainModel()
            model.train([(d["domain"], self.chunks(d["id"])) for d in taught], [self.chunks(d["id"]) for d in unlabelled])
            model.key = key
            for m in model.report.get("mistakes", []):
                m["paper"] = taught[m["paper"]]["title"]
            saved.write_bytes(pickle.dumps(model))
        self.domains, self.report = model, model.report
        for d in self.rows("select id from docs where taught=0" + ("" if fresh else " and guess is null")):
            self.recognise(d["id"])
        return self.report

    def recognise(self, doc):
        g = self.domains.recognise(self.chunks(doc))
        with self.lock, self.db:
            self.db.execute("update docs set domain=?, guess=? where id=?", (g["domain"], json.dumps(g), doc))
        return g

    def teach_domain(self, doc, domain):
        with self.lock, self.db:
            self.db.execute("update docs set domain=?, taught=1 where id=?", (domain.strip(), doc))

    def discover(self):
        """Propose a domain for every unconfirmed paper: the recognised one, or a new group named by its own key words."""
        docs = [d for d in self.rows("select id,title,domain from docs where taught=0") if self.chunks(d["id"])]
        new = [d for d in docs if d["domain"] in (None, dom.NEW)]
        groups, names = dom.discover([self.chunks(d["id"]) for d in new])
        return [dict(**d, proposal=names[g]) for d, g in zip(new, groups)] + [dict(**d, proposal=d["domain"]) for d in docs if d not in new]

    # ---- growth & evaluation

    def _retrieval_eval(self, sample_n=16):
        """Fast self-test: check whether distinctive terms from stored items retrieve their own source in top-5."""
        items = self.rows(
            "select i.id, i.doc, i.text, i.section, d.title from items i "
            "join docs d on d.id=i.doc where i.kind in ('text', 'figure') and length(i.text) > 120"
        )
        if not items:
            return None
        rng = random.Random(7)
        picked = rng.sample(items, min(sample_n, len(items)))
        hits = 0
        for it in picked:
            words = _tokens(f"{it['title']} {it['section']} {it['text'][:500]}")
            if not words:
                continue
            q = " ".join(list(dict.fromkeys(words))[:6])
            found = self.search(q, k=5)
            if any(r["id"] == it["id"] or r["doc"] == it["doc"] for r in found):
                hits += 1
        return hits / len(picked)

    def _compute_growth(self, d_acc, r_acc):
        d_row = self.rows("select count(*) n, coalesce(sum(pages), 0) p from docs")[0]
        f_row = self.rows("select count(*) n, coalesce(sum(meta like '%\"analysis\"%'), 0) a from items where kind='figure'")[0]
        scores = [s for s in (d_acc, r_acc) if s is not None]
        combined = sum(scores) / len(scores) if scores else 0.0

        chosen = mdl.MODEL_STAGES[0]
        for s in mdl.MODEL_STAGES:
            idx, _, min_docs, min_pages, min_eval, *_ = s
            if d_row["n"] >= min_docs and d_row["p"] >= min_pages and (idx <= 1 or combined >= min_eval):
                chosen = s

        cfg = mdl.stage_config(chosen[0])
        p_stats = self.domains.parameter_stats()
        b_info = self.brain.info()
        target_neural = estimate_neural_params(cfg)
        return dict(
            name=NAME,
            creator=CREATOR,
            purpose=PURPOSE,
            stage=cfg["stage"],
            stage_name=cfg["stage_name"],
            docs=d_row["n"],
            pages=d_row["p"],
            figures=f_row["n"],
            studied=f_row["a"],
            local_params=p_stats["total_params"],
            vocab_size=p_stats["vocab_size"],
            weight_params=p_stats["weight_params"],
            neural_loaded=b_info["loaded"],
            neural_params=b_info["params"],
            target_neural_params=target_neural,
            d_model=cfg["d_model"],
            n_enc=cfg["n_enc"],
            n_dec=cfg["n_dec"],
            n_heads=cfg["n_heads"],
            d_ff=cfg["d_ff"],
            vocab_cap=cfg["vocab_cap"],
            train_steps=cfg["train_steps"],
            domain_acc=d_acc,
            retrieval_acc=r_acc,
            combined_score=combined if scores else None,
        )

    def growth_status(self):
        last = self.rows("select * from evals order by id desc limit 1")
        r_acc = last[0]["retrieval_acc"] if last else None
        return self._compute_growth(self.report.get("accuracy"), r_acc)

    def evaluate(self):
        """Evaluate domain + retrieval accuracy, compute target architecture stage, and record a growth snapshot."""
        self.train_domains()
        r_acc = self._retrieval_eval()
        g = self._compute_growth(self.report.get("accuracy"), r_acc)

        last = self.rows("select * from evals order by id desc limit 1")
        same = (
            last
            and last[0]["docs"] == g["docs"]
            and last[0]["pages"] == g["pages"]
            and last[0]["studied"] == g["studied"]
            and last[0]["local_params"] == g["local_params"]
            and last[0]["neural_params"] == g["neural_params"]
            and last[0]["stage"] == g["stage"]
            and round(last[0]["combined_score"] or 0, 3) == round(g["combined_score"] or 0, 3)
        )
        if not same:
            with self.lock, self.db:
                self.db.execute(
                    "insert into evals(ts,docs,pages,figures,studied,local_params,neural_params,stage,stage_name,d_model,layers,vocab_cap,domain_acc,retrieval_acc,combined_score) "
                    "values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (time.time(), g["docs"], g["pages"], g["figures"], g["studied"], g["local_params"], g["neural_params"],
                     g["stage"], g["stage_name"], g["d_model"], g["n_enc"], g["vocab_cap"], g["domain_acc"], g["retrieval_acc"], g["combined_score"]),
                )
        return g

    def growth_history(self, limit=12):
        return self.rows("select * from evals order by id desc limit ?", limit)

    def load_checkpoint(self, path):
        info = self.brain.install_checkpoint(path)
        self.index()
        return info, self.evaluate()

    # ---- finding

    def index(self, tell=lambda i, n, t: None):
        """Give every passage and figure a dense vector using PagelvoNet's trained encoder."""
        if not self.brain.can_embed():
            return 0
        todo = self.rows("select id,section,text from items where vec is null or embedder is not ?", self.brain.embedder)
        for i in range(0, len(todo), 64):
            part = todo[i:i + 64]
            tell(i, len(todo), "indexing")
            v = self.brain.embed([f"{r['section']}\n{r['text']}" for r in part])
            with self.lock, self.db:
                self.db.executemany("update items set vec=?, embedder=? where id=?", [(x.tobytes(), self.brain.embedder, r["id"]) for x, r in zip(v, part)])
        self._vecs = None
        return len(todo)

    def search(self, query, docs=None, k=8):
        """Word match and learned neural meaning match, merged by rank."""
        words = list(dict.fromkeys(_tokens(query))) or _tokens(query + " x")
        scores = {}
        fts = " OR ".join(f'"{w}"' for w in words)
        with self.lock:
            hits = self.db.execute("select rowid from words where words match ? order by bm25(words) limit 200", (fts,)).fetchall() if fts else []
        for rank, (i,) in enumerate(hits):
            scores[i] = 1 / (20 + rank)
        if self.brain.can_embed():
            if self._vecs is None:
                rows = self.rows("select id,vec from items where vec is not null and embedder=?", self.brain.embedder)
                self._vecs = (np.array([r["id"] for r in rows]), np.frombuffer(b"".join(r["vec"] for r in rows), np.float32).reshape(len(rows), -1)) if rows else (np.array([]), None)
            ids, V = self._vecs
            if len(ids):
                sim = V @ self.brain.embed([query], query=True)[0]
                for rank, j in enumerate(sim.argsort()[::-1][:200]):
                    scores[int(ids[j])] = scores.get(int(ids[j]), 0) + 1 / (20 + rank)
        if not scores:
            return []
        marks = ",".join("?" * len(scores))
        found = self.rows(f"select i.*, d.title, d.domain, d.file from items i left join docs d on d.id=i.doc where i.id in ({marks})", *scores)
        num = re.search(r"\b(fig(?:ure)?|table|algorithm)\.?\s*(\d+(?:\.\d+)*)", query, re.I)
        out = []
        for r in found:
            if docs and r["doc"] not in docs and r["kind"] != "note":
                continue
            r["meta"] = json.loads(r["meta"])
            r["score"] = scores[r["id"]]
            if r["kind"] == "figure" and LOOKS.search(query):
                r["score"] *= 2.4 if r["meta"]["kind"] == "Table" and re.search(r"\btables?\b", query, re.I) else 1.6
                if num and r["meta"]["number"] == num.group(2) and r["meta"]["kind"][:3].lower() == num.group(1)[:3].lower():
                    r["score"] *= 3
            if r["kind"] == "note":
                r["score"] *= 2.5
            title = set(_tokens(r["title"] or ""))
            title |= {"".join(w[0] for w in re.findall(r"\b(?!The\b|An\b)[A-Z][a-z]+", r["title"] or "")).lower()} - {""}
            r["score"] *= 1 + .5 * min(1, sum(1 if len(w) > 4 else 2 for w in title & set(words)) / 2)
            out.append(r)
        return sorted(out, key=lambda r: -r["score"])[:k]

    # ---- answering

    @staticmethod
    def where(r):
        if r["kind"] == "note":
            return "your own note"
        what = f", {r['meta']['kind']} {r['meta']['number']}".rstrip() if r["kind"] == "figure" else ""
        return f"{r['title']}{what}, p. {r['page']}" + (f"-{r['page_end']}" if r["page_end"] != r["page"] else "")

    def _seed_answer(self, growth):
        skills_md = "\n".join(f"- {s}." for s in SKILLS)
        neural = (
            f"The network I was trained with has {growth['neural_params']:,} parameters."
            if growth["neural_loaded"]
            else f"My network is not loaded yet. The next one to train has about {growth['target_neural_params']:,} parameters (d_model={growth['d_model']}, layers={growth['n_enc']})."
        )
        return (
            f"I am **{NAME}**, built by **{CREATOR}**. I read your papers and books and explain them, and I show the page behind every statement. What your papers do not say, I do not make up.\n\n"
            "### What you can ask me\n\n"
            "- **What something is, how it works, or why it is done:** “How does multi-head attention work?”\n"
            "- **A diagram or a table:** “Explain Figure 1”\n"
            "- **A whole paper:** “Summarise this paper”, “Evaluate this paper”, “What are its limits?”\n"
            "- **Two things side by side:** “Compare fine-tuning and prompting”\n"
            "- **More about my last answer:** “Why?”, “Tell me more”, “In simpler words”\n\n"
            f"### What I can do\n\n{skills_md}\n\n"
            f"### How far I have grown\n\nStage {growth['stage']}, {growth['stage_name']}: {growth['docs']} papers learned. {neural}"
        )

    def ask(self, question, docs=None, k=8, before=None):
        """-> {answer, sources, figures, doubts, ...}. Every claim carries [n]; doubts lists the sentences that failed the check.

        The explanation itself is put together in explain.py. `before` is the `focus` of the previous answer, so that "why?" and "explain more" work.
        `k` is kept for older callers: explain.py reads as many passages as a question needs.
        """
        plain = lambda answer: dict(answer=answer, sources=[], figures=[], doubts=[])
        growth = self.growth_status()
        if THANKS_RE.match(question):
            return plain("You are welcome. Ask me anything else about your papers.")
        if HELLO_RE.match(question):
            return plain(f"Hello, I am **{NAME}**. I explain what is in your papers, with their diagrams and the page behind every statement. "
                         + (f"Ask me about any of the {growth['docs']} I have read, or add another PDF." if growth["docs"] else "Add a PDF to begin."))
        if SELF_RE.search(question) or (growth["docs"] == 0 and IDENTITY_RE.search(question)):
            if self.llm.available():
                answer = self.llm.answer_identity(question)
            else:
                answer = self.brain.generate(f"Identity & skills query: {question}") if self.brain.can_chat() and NAME_RE.search(question) else None
            return plain(answer or self._seed_answer(growth))
        if growth["docs"] == 0:
            return plain("My library is still empty, so I have nothing to explain yet. Add a PDF with the + button in the browser, or with `python brain.py learn <pdf or folder>`, and ask me again.")
        if TIMELINE_RE.search(question):
            return self._ask_timeline(question, docs)
        if DEEP_RE.search(question):
            return self._ask_deep(question, docs)
        r = explain.answer(self, question, docs, before)
        if (
            self.llm.available()
            and r.get("sources")
            and not r.get("refused")
            and r.get("kind") in ("what", "how", "why", "general", "summary", "compare", "results", "limits")
        ):
            llm_ans = self.llm.answer_from_passages(question, r["sources"])
            if llm_ans and "does not answer this" not in llm_ans.lower():
                llm_doubts = check(re.sub(r"(?m)^#+ .*$|!\[[^\]]*\]\([^)]*\)", "", llm_ans), r["sources"])
                if not llm_doubts:
                    r = r | dict(answer=llm_ans, note=(r.get("note") or "Synthesized locally by Pagelvo 4B from the cited pages."))
        return r | dict(doubts=check(re.sub(r"(?m)^#+ .*$|!\[[^\]]*\]\([^)]*\)", "", r["answer"]), r["sources"]) if r["sources"] and not r["refused"] else [])

    def _ask_timeline(self, question, docs=None):
        """Answer sector evolution questions (Origin -> Today -> Feasible Future) in chat."""
        sector = re.sub(
            r"^(?:please\s+)?(?:show|give|explain|tell me)?\s*(?:the\s+)?(?:timeline|evolution)\s+(?:of|for|on)?\s*",
            "",
            question.strip(),
            flags=re.I,
        ).strip(" ?.")
        rep = deep_research.sector_timeline(self, sector=sector or "AI", limit=max(12, len(docs) if docs else 12), docs=docs)
        lines = [f"Evolution of **{rep['sector']}** across **{len(rep['papers'])} sources** ({rep['year_span']}):"]
        for heading, bucket in [("### Origin (How it started)", rep["origin"]), ("### Modern day (What today has)", rep["modern"])]:
            lines.append(f"\n{heading}")
            for entry in bucket:
                lines.append(f"- **{entry['title']}** ({entry['year']}, {entry['source_type']}): {entry['summary']} [{entry['cite']}].")
        if rep["evolution"]:
            lines.append("\n### How it changed (Origin ↔ Today)")
            for m in rep["evolution"]:
                ev = m["evaluation"]
                lines.append(f"- **{explain.short_name(m['a']['title'])} ({m['a']['year']})** → **{explain.short_name(m['b']['title'])} ({m['b']['year']})**: {ev['stronger_evidence']}")
                for d in ev["disagreements"][:1]:
                    lines.append(f"  - Shift / tension: {d}")
        if rep["future"]:
            lines.append("\n### Feasible next directions (inference: for team verification)")
            for h in rep["future"]:
                lines.append(f"- **{h['title']}:** {h['idea']} *How to test:* {h['how_to_test']}")
        chat_sources = [
            dict(
                id=idx,
                doc=s["doc"],
                kind="note" if s["kind"] == "note" else "text",
                page=s["page"],
                page_end=s["page_end"],
                section=s["section"],
                text=s["text"],
                image=None,
                meta={},
                title=s["title"],
                domain=s["domain"],
                score=1.0,
            )
            for idx, s in enumerate(rep["sources"], 1)
        ]
        return dict(answer="\n".join(lines), sources=chat_sources, figures=[], doubts=[], next=["Explain it more simply"], note=rep["disclaimer"], kind="timeline", refused=False)

    def _ask_deep(self, question, docs=None):
        """Run deep cross-document research from chat and return standard ask() payload with [n] citations."""
        topic = re.sub(
            r"^(?:please\s+)?(?:run\s+)?(?:deep\s+research(?:\s+on)?|match\s+(?:chapters?|sections?)(?:\s+on)?|"
            r"form\s+(?:something\s+new|new\s+ideas?)(?:\s+(?:on|about|from))?|propose\s+(?:new\s+)?(?:ideas?|hypothes[ie]s)(?:\s+(?:on|about|for))?)\s*",
            "",
            question.strip(),
            flags=re.I,
        ).strip(" ?.")
        rep = deep_research.run_deep_research(self, target=topic or None, limit=max(8, len(docs) if docs else 8), top_pairs=4, docs=docs)
        lines = [f"Deep research across **{len(rep['papers'])} papers** ({rep['sections_studied']} sections studied):"]
        if rep["matches"]:
            lines.append("\n### Matched chapters & evaluation")
            for m in rep["matches"]:
                ev = m["evaluation"]
                lines.append(f"- **{explain.short_name(m['a']['title'])} ({m['a']['section']}, p. {m['a']['pages']})** ↔ **{explain.short_name(m['b']['title'])} ({m['b']['section']}, p. {m['b']['pages']})** ({ev['relation']}):")
                for x in ev["agreements"][:1]:
                    lines.append(f"  - Agree: {x}")
                for x in ev["disagreements"][:1]:
                    lines.append(f"  - Contrast: {x}")
                lines.append(f"  - Stronger evidence: {ev['stronger_evidence']}")
                for x in ev["uncovered_gaps"][:1]:
                    lines.append(f"  - Gap: {x}")
        else:
            lines.append("\nNo strong cross-document section matches were found for this topic yet.")
        if rep["hypotheses"]:
            lines.append("\n### Candidate new ideas (inference: for team verification)")
            for h in rep["hypotheses"]:
                lines.append(f"- **{h['title']}:** {h['idea']} *How to test:* {h['how_to_test']}")
        chat_sources = [
            dict(
                id=idx,
                doc=s["doc"],
                kind="note" if s["kind"] == "note" else "text",
                page=s["page"],
                page_end=s["page_end"],
                section=s["section"],
                text=s["text"],
                image=None,
                meta={},
                title=s["title"],
                domain=s["domain"],
                score=1.0,
            )
            for idx, s in enumerate(rep["sources"], 1)
        ]
        return dict(answer="\n".join(lines), sources=chat_sources, figures=[], doubts=[], next=["Explain it more simply"], note=rep["disclaimer"], kind="deep", refused=False)

    def digest(self, doc):
        """One paper as problem / method / data / results / limits, each with its page."""
        saved = json.loads(self.rows("select digest from docs where id=?", doc)[0]["digest"] or "{}")
        if saved.get("by") != "explain":        # digests saved before explain.py existed were one copied fragment each
            saved = dict(by="explain", parts=explain.digest(self, doc))
            with self.lock, self.db:
                self.db.execute("update docs set digest=? where id=?", (json.dumps(saved), doc))
        return saved["parts"]

    def live_sync(self, sector, max_papers=4, max_news=3, download_pdfs=True, tell=print):
        """Fetch latest papers and modern AI news for a sector, tag dates/source_type, and index without retraining."""
        sector_domain = re.sub(r"\s+", "_", sector.strip().lower())[:60] or None
        tell(f"Fetching live papers & AI news for: {sector}")
        fetched = scraper.fetch_live_sector(sector, max_papers=max_papers, max_news=max_news)
        known = [d["title"] for d in self.rows("select title from docs")]
        pdf_dir = self.home / "web_pdfs" / (sector_domain or "live")
        papers_added, news_added, skipped, items = 0, 0, 0, []

        for p in fetched["papers"]:
            if any(scraper.same_title(p["title"], t) for t in known):
                skipped += 1
                continue
            learned = None
            if download_pdfs and p.get("pdf_url"):
                fname = scraper.download_pdf(p["pdf_url"], pdf_dir)
                if fname:
                    try:
                        learned = self.learn(
                            fname,
                            domain=sector_domain,
                            source_type="live_paper",
                            published_year=p["published_year"],
                            published_at=p["published_at"],
                        )
                    except Exception:
                        fname.unlink(missing_ok=True)
                        learned = None
            if learned is None and p.get("summary"):
                doc = hashlib.sha256(p["url"].encode("utf-8")).hexdigest()[:12]
                if not self.rows("select id from docs where id=?", doc):
                    with self.lock, self.db:
                        self.db.execute(
                            "insert into docs(id,file,title,abstract,pages,scanned,domain,taught,added,published_year,published_at,source_type) values(?,?,?,?,?,?,?,?,?,?,?,?)",
                            (doc, p["url"], p["title"], p["summary"], 1, 0, sector_domain, int(bool(sector_domain)), time.time(), p["published_year"], p["published_at"], "live_paper"),
                        )
                        self._add(doc, "text", 1, 1, "Abstract", p["summary"])
                    deep_research.study_sections(self, doc=doc)
                    learned = dict(id=doc, title=p["title"], new=True, published_year=p["published_year"])
            if learned and learned.get("new"):
                papers_added += 1
                known.append(learned["title"])
                items.append(dict(title=learned["title"], year=p["published_year"], source_type="live_paper"))
                tell(f"[LIVE PAPER {p['published_year']}] {learned['title'][:68]}")

        for n in fetched["news"]:
            doc = hashlib.sha256(n["url"].encode("utf-8")).hexdigest()[:12]
            if self.rows("select id from docs where id=?", doc) or any(scraper.same_title(n["title"], t) for t in known):
                skipped += 1
                continue
            chunks = n["chunks"]
            with self.lock, self.db:
                self.db.execute(
                    "insert into docs(id,file,title,abstract,pages,scanned,domain,taught,added,published_year,published_at,source_type) values(?,?,?,?,?,?,?,?,?,?,?,?)",
                    (doc, n["url"], n["title"], chunks[0], len(chunks), 0, sector_domain, int(bool(sector_domain)), time.time(), n["published_year"], n["published_at"], "live_news"),
                )
                for idx, ch in enumerate(chunks, 1):
                    self._add(doc, "text", idx, idx, "Live news", ch)
            deep_research.study_sections(self, doc=doc)
            news_added += 1
            known.append(n["title"])
            items.append(dict(title=n["title"], year=n["published_year"], source_type="live_news"))
            tell(f"[LIVE NEWS {n['published_year']}] {n['title'][:68]}")

        if papers_added or news_added:
            self.index()
            self.train_domains()
            self.evaluate()
        return dict(sector=sector, papers_added=papers_added, news_added=news_added, skipped=skipped, items=items)

    def sector_timeline(self, sector, limit=12):
        return deep_research.sector_timeline(self, sector=sector, limit=limit)

    def study_sections(self, doc=None, force=False, tell=lambda i, n, t: None):
        return deep_research.study_sections(self, doc=doc, force=force, tell=tell)

    def deep_research(self, target=None, limit=8, top_pairs=5, docs=None):
        return deep_research.run_deep_research(self, target=target, limit=limit, top_pairs=top_pairs, docs=docs)

    def _pick_papers(self, target=None, limit=8):
        if target:
            by_dom = self.rows("select id, title, domain from docs where domain=? order by added desc limit ?", target, limit)
            if by_dom:
                return [dict(r) for r in by_dom]
            seen, picked = set(), []
            for r in self.search(target, k=max(24, limit * 4)):
                if r["doc"] and r["doc"] not in seen:
                    seen.add(r["doc"])
                    picked.append(dict(id=r["doc"], title=r["title"], domain=r["domain"]))
                    if len(picked) >= limit:
                        break
            if picked:
                return picked
        return [dict(r) for r in self.rows("select id, title, domain from docs order by added desc limit ?", limit)]

    def gaps(self, target=None, limit=8):
        """Cross-paper pattern & loophole scan across a domain or topic, grounded with page citations."""
        papers = self._pick_papers(target, limit=limit)
        patterns, loopholes, sources = [], [], []
        for p in papers:
            dig = self.digest(p["id"])
            for kind, bucket in [("method", patterns), ("limits", loopholes)]:
                entry = dig.get(kind, {})
                txt = (entry.get("text") or "").strip()
                if txt and txt != "not stated" and len(_tokens(txt)) >= 5 and not _is_boilerplate(txt):
                    idx = len(sources) + 1
                    sources.append(dict(title=p["title"], domain=p["domain"], page=entry.get("page", 1), kind=kind))
                    bucket.append(f"{txt.rstrip('.')} [{idx}].")
            lim_hits = self.search(f"{target or ''} limitation failure drawback assumption open problem", [p["id"]], k=3)
            for h in lim_hits:
                sent = explain.excerpt(self, target, [h], "limit")
                if sent and len(_tokens(sent)) >= 5 and not _is_boilerplate(sent) and not any(sent[:40] in x for x in loopholes):
                    idx = len(sources) + 1
                    sources.append(dict(title=p["title"], domain=p["domain"], page=h["page"], kind="excerpt"))
                    loopholes.append(f"{sent.rstrip('.')} [{idx}].")
                    break
        return dict(scope=target or "library", papers=papers, patterns=patterns, gaps=loopholes, sources=sources)

    def plan(self, goal, limit=6):
        """Synthesize existing methods, documented loopholes, and proposed design steps for a research goal."""
        gap_report = self.gaps(goal, limit=limit)
        sources = list(gap_report["sources"])
        approaches, notes = [], []
        seen_docs = set()
        for r in self.search(f"{goal} method defense mechanism architecture framework", k=max(16, limit * 3)):
            if r["kind"] == "note":
                idx = len(sources) + 1
                sources.append(dict(title="your own note", domain=None, page=1, kind="note"))
                notes.append(f"{r['text'][:240].rstrip('.')} [{idx}].")
                continue
            if r["doc"] in seen_docs:
                continue
            sent = explain.excerpt(self, goal, [r], "ways")
            if sent and len(_tokens(sent)) >= 5 and not _is_boilerplate(sent):
                idx = len(sources) + 1
                sources.append(dict(title=r["title"], domain=r["domain"], page=r["page"], kind="method"))
                approaches.append(f"{sent.rstrip('.')} [{idx}].")
                seen_docs.add(r["doc"])
            if len(approaches) >= limit:
                break
        return dict(
            goal=goal,
            papers=gap_report["papers"],
            approaches=approaches or gap_report["patterns"],
            loopholes=gap_report["gaps"],
            notes=notes,
            sources=sources,
        )


def _is_boilerplate(text):
    return bool(re.search(r"did you describe|thank .{0,40} for (?:review|comments)|broader impact|checklist|\[yes\]|\[no\]|\[n/a\]", text, re.I))


def check(answer, sources):
    """Mechanical fact check: each sentence must cite a source, and its numbers and key words must occur in that source."""
    doubts = []
    body = re.sub(r"([.!?])\s*((?:\[\d+(?:\s*,\s*\d+)*\]\s*)+)", r" \2\1 ", answer)
    for s in re.split(r"(?<=[.!?])(?<!\bal\.)(?<!e\.g\.)(?<!i\.e\.)(?<!\bcf\.)(?<!\bvs\.)(?<!\bSec\.)(?<!\bFig\.)(?<!\bEq\.)(?<!\bApp\.)(?<!\b[A-Z]\.)\s+(?=[^a-z\s])|\n+", body):
        s = s.strip(" -*#>")
        plain = re.sub(r"\[[\d,\s]+\]", "", s)
        if len(_tokens(plain)) < 4 or s.endswith(":") or re.search(r"inference:|^(?:Also|Words) printed in the picture|^The pictures I do have|does not cover|not (?:stated|contain|covered|mentioned)", s, re.I):
            continue
        cited = [int(n) - 1 for g in re.findall(r"\[([\d,\s]+)\]", s) for n in re.findall(r"\d+", g)]
        cited = [sources[n] for n in cited if 0 <= n < len(sources)]
        if not cited:
            doubts.append((plain.strip(), "no source given"))
            continue
        text = " ".join(f"{r['text']} {r['section']} {r['title']}" for r in cited).lower().replace(",", "")
        missing = [n for n in re.findall(r"\d*\.?\d+", plain.replace(",", "")) if not re.search(rf"(?<![\d.]){re.escape(n)}(?!\d)", text)]
        if missing:
            seen = any(r["kind"] == "figure" for r in cited)
            doubts.append((plain.strip(), f"{', '.join(missing)} " + ("is not printed with the cited figure, check the picture" if seen else "is not on the cited page")))
            continue
        w = set(_tokens(plain))
        if sum(t[:5] in text for t in w) < len(w) * .4:
            doubts.append((plain.strip(), "wording has little in common with the cited page"))
    return doubts


def learn_files(lib, files, tell=print):
    """files: [(path, domain or None)]. PDFs are read in parallel, one per processor pair, then stored one by one."""
    known = {d["id"] for d in lib.rows("select id from docs")}
    jobs, n = {}, 0
    cores = os.cpu_count() or 2
    workers = max(1, min(6, cores // 2, len(files)))
    with ProcessPoolExecutor(workers, initializer=limit_ocr_threads, initargs=(max(1, min(4, cores // workers)),)) as pool:
        for path, label in files:
            doc = file_id(path)
            jobs[pool.submit(int) if doc in known else pool.submit(read_pdf, str(path), str(lib.home / "figures" / doc))] = (path, label)
        for job in as_completed(jobs):
            path, label = jobs[job]
            n += 1
            try:
                r = lib.learn(path, label, job.result() or None)
                tell(f"[{n}/{len(files)}] {r['title'][:70]}" + (f"  ({r['pages']} pages, {r['figures']} figures)" if r["new"] else "  (already known)"))
            except Exception as e:
                tell(f"[{n}/{len(files)}] SKIPPED {Path(path).name}: {e}")
    lib.index()
    rep = lib.train_domains()
    lib.evaluate()
    return rep


def learn_folder(lib, folder, tell=print):
    """Learn every PDF below a folder. A PDF inside a sub-folder takes the sub-folder's name as its domain."""
    folder = Path(folder)
    if folder.is_file():
        return learn_files(lib, [(folder, None)], tell)
    return learn_files(lib, [(p, None if p.parent == folder or p.parent.name.startswith("_") else p.parent.name) for p in sorted(folder.rglob("*.pdf"))], tell)


if __name__ == "__main__":
    cmd, arg = (sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "") if len(sys.argv) > 1 else ("status", "")
    lib = Library()
    if cmd == "learn":
        rep = learn_folder(lib, arg)
        g = lib.growth_status()
        if rep.get("tested"):
            print(f"Domain model: {rep['correct']}/{rep['tested']} papers recognised correctly while hidden from training")
        print(f"Growth: Stage {g['stage']} ({g['stage_name']}) | {g['local_params']:,} local params | Kaggle target ~{g['target_neural_params']:,} params (d_model={g['d_model']}, layers={g['n_enc']})")
    elif cmd == "study":
        print("studied", lib.study(tell=lambda i, n, t: print(f"[{i + 1}/{n}] {t}")), "figures")
        lib.index()
        lib.evaluate()
    elif cmd == "eval":
        g = lib.evaluate()
        print(f"Stage {g['stage']} ({g['stage_name']}): {g['docs']} docs, {g['local_params']:,} local params, "
              f"domain_acc={g['domain_acc']}, retrieval_acc={g['retrieval_acc']}, target_neural~{g['target_neural_params']:,}")
    elif cmd == "scrape":
        dom_arg = sys.argv[3] if len(sys.argv) > 3 else None
        res = lib.learn_web(arg, domain=dom_arg, download_pdfs=True)
        for r in res:
            print(f"{'NEW' if r['new'] else 'KNOWN'} | {r['title'][:70]} ({r['url']}) | pdfs={len(r.get('pdfs_learned', []))}")
        g = lib.growth_status()
        print(f"Growth: Stage {g['stage']} ({g['stage_name']}) | {g['docs']} docs | {g['local_params']:,} local params")
    elif cmd == "research":
        keep = "--no-keep" not in sys.argv
        pos = [a for a in sys.argv[3:] if not a.startswith("--")]
        dom_arg = pos[0] if pos else None
        max_p = int(pos[1]) if len(pos) > 1 else 5
        rep = lib.research(arg, domain=dom_arg, max_pdfs=max_p, keep_pdfs=keep)
        g = rep["growth"]
        print(
            f"Research complete: {rep['pdfs_learned']} new PDFs, {rep['web_docs']} web pages, "
            f"{rep['figures_extracted']} figures extracted, {rep['figures_studied']} studied | "
            f"Stage {g['stage']} ({g['stage_name']}), {g['local_params']:,} local params"
        )
    elif cmd == "ask":
        r = lib.ask(arg)
        pictures = {f["id"]: f["image"] for f in r["figures"]}
        print(re.sub(r"\(figure:(\d+)\)", lambda m: f"({pictures[int(m[1])]})", r["answer"]), "\n")
        for i, s in enumerate(r["sources"]):
            print(f"[{i + 1}] {lib.where(s)}" + (f"  {s['image']}" if s["kind"] == "figure" else ""))
        for s, why in r["doubts"]:
            print(f"CHECK THIS: {s} ({why})")
    elif cmd == "live":
        max_p = int(sys.argv[3]) if len(sys.argv) > 3 else 4
        rep = lib.live_sync(arg or "artificial intelligence", max_papers=max_p, max_news=3)
        print(f"Live sync ({rep['sector']}): +{rep['papers_added']} papers, +{rep['news_added']} news, {rep['skipped']} skipped")
    elif cmd == "timeline":
        rep = lib.sector_timeline(arg or "transformers")
        print(f"=== Sector Timeline: {rep['sector']} ({rep['year_span']}, {len(rep['papers'])} sources) ===")
        print("\n1. Origin (How it started):")
        for e in rep["origin"]:
            print(f" - [{e['cite']}] {e['title']} ({e['year']}, {e['source_type']}): {e['summary']}")
        print("\n2. Modern Day (Today):")
        for e in rep["modern"]:
            print(f" - [{e['cite']}] {e['title']} ({e['year']}, {e['source_type']}): {e['summary']}")
        print("\n3. Origin <-> Today Comparison:")
        for m in rep["evolution"]:
            print(f" * {m['a']['title']} ({m['a']['year']}) -> {m['b']['title']} ({m['b']['year']}): {m['evaluation']['stronger_evidence']}")
        print("\n4. Feasible Future Directions:")
        for h in rep["future"]:
            print(f" * {h['title']}\n   Idea: {h['idea']}\n   Test: {h['how_to_test']}")
        print("\nSources:")
        for i, s in enumerate(rep["sources"], 1):
            print(f"[{i}] {s['title']} ({s.get('year') or '?'}, {s.get('source_type') or s['kind']}), p. {s['page']}")
    elif cmd == "sections":
        n = lib.study_sections(doc=arg or None, force=True, tell=lambda i, m, t: print(f"[{i + 1}/{m}] {t}"))
        print(f"Studied {n} sections/chapters.")
    elif cmd == "deep":
        rep = lib.deep_research(arg or None)
        print(f"=== Deep Cross-Document Research ({rep['scope']}, {len(rep['papers'])} papers, {rep['sections_studied']} sections) ===")
        print("\nMatched Chapters & Sections:")
        for m in rep["matches"]:
            ev = m["evaluation"]
            print(f"\n* {m['a']['title']} ({m['a']['section']}, p. {m['a']['pages']}) <-> {m['b']['title']} ({m['b']['section']}, p. {m['b']['pages']}) [sim={m['similarity']:.2f}, rel={ev['relation']}]")
            for a in ev["agreements"]:
                print("   Agree:", a)
            for d in ev["disagreements"]:
                print("   Contrast:", d)
            print("   Evidence:", ev["stronger_evidence"])
            for g_item in ev["uncovered_gaps"]:
                print("   Gap:", g_item)
        print("\nCandidate New Ideas:")
        for h in rep["hypotheses"]:
            print(f"\n* {h['title']}\n   Idea: {h['idea']}\n   Reasoning: {h['reasoning']}\n   Test: {h['how_to_test']}")
        print("\nSources:")
        for i, s in enumerate(rep["sources"], 1):
            print(f"[{i}] {s['title']} ({s['section']}), p. {s['page']}")
    elif cmd == "gaps":
        rep = lib.gaps(arg or None)
        print(f"=== Cross-paper Patterns & Loopholes ({rep['scope']}, {len(rep['papers'])} papers) ===")
        print("\nPatterns & Methods:")
        for p in rep["patterns"]:
            print(" -", p)
        print("\nDocumented Loopholes & Limits:")
        for g_item in rep["gaps"]:
            print(" -", g_item)
        print("\nSources:")
        for i, s in enumerate(rep["sources"], 1):
            print(f"[{i}] {s['title']}, p. {s['page']} ({s['kind']})")
    elif cmd == "plan":
        rep = lib.plan(arg)
        print(f"=== Research Plan: {rep['goal']} ({len(rep['papers'])} papers) ===")
        print("\n1. Existing Approaches:")
        for a in rep["approaches"]:
            print(" -", a)
        print("\n2. Known Loopholes & Constraints:")
        for g_item in rep["loopholes"]:
            print(" -", g_item)
        if rep["notes"]:
            print("\n3. Your Notes:")
            for n in rep["notes"]:
                print(" -", n)
        print("\nSources:")
        for i, s in enumerate(rep["sources"], 1):
            print(f"[{i}] {s['title']}, p. {s['page']} ({s['kind']})")
    else:
        g = lib.growth_status()
        b = lib.brain.info()
        print(f"{NAME} (Built by {CREATOR}) — Stage {g['stage']}: {g['stage_name']}")
        print(f"Library: {g['docs']} documents, {g['pages']} pages, {g['figures']} figures ({g['studied']} studied)")
        print(f"Local domain model: {g['local_params']:,} parameters ({g['vocab_size']:,} vocab + {g['weight_params']:,} weights)")
        d_str = f"{g['domain_acc']:.0%}" if g["domain_acc"] is not None else "n/a"
        r_str = f"{g['retrieval_acc']:.0%}" if g["retrieval_acc"] is not None else "n/a"
        print(f"Evaluation: domain={d_str}, retrieval={r_str}")
        if b["loaded"]:
            print(f"Neural checkpoint ({b['device']}): {b['params']:,} parameters (d_model={b['d_model']}, layers={b['layers']}, vocab={b['vocab_size']:,}) from {b['checkpoint']}")
        else:
            print(f"Neural checkpoint: not trained yet (Kaggle T4 target for Stage {g['stage']}: ~{g['target_neural_params']:,} params, d_model={g['d_model']}, layers={g['n_enc']}, vocab={g['vocab_cap']:,})")
        print(f"Apify web scraper: {'configured' if scraper.get_apify_token() else 'not configured (set APIFY_API_TOKEN in .env)'}")
        llm_st = lib.llm.status()
        if llm_st["available"]:
            print(f"Frontier LLM ({llm_st['backend']}): {llm_st['model']} at {llm_st['url']}")
        else:
            print(f"Frontier LLM: not active (optional: start llama-server on {llm_st['url']})")
        for d in lib.rows("select domain, count(*) n from docs group by domain order by n desc"):
            print(f"  {d['domain']}: {d['n']}")
