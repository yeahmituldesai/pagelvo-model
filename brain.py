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

import domain as dom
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

# Questions about Pagelvo itself. Narrower than IDENTITY_RE: these skip the library, whose passages would drown them out.
SELF_RE = re.compile(
    r"\b(who|what) are you\b|\bwho (made|built|created|designed|trained) (you|pagelvo)\b|\bwho am i talking to\b|"
    r"\byour (name|creator|maker|purpose|skills)\b|\bintroduce yourself\b|\bwhat can you do\b|\bwho is (pagelvo|raithymon)\b",
    re.I,
)


def estimate_neural_params(cfg, vocab_size=None):
    """Exact parameter count formula matching PagelvoNet for any architecture stage."""
    d = cfg["d_model"]
    v = vocab_size or cfg["vocab_cap"]
    mid = max(32, d // 2)
    vision = (3 * mid * 16 + mid) + (mid * d * 16 + d) + 64 * d
    emb = v * d + (cfg["max_len"] + 8) * d + 4 * d
    enc_blk = 2 * d + (4 * d * d) + 2 * d + (d * cfg["d_ff"] + cfg["d_ff"]) + (cfg["d_ff"] * d + d)
    dec_blk = 4 * d + (8 * d * d) + 2 * d + (d * cfg["d_ff"] + cfg["d_ff"]) + (cfg["d_ff"] * d + d)
    heads = (2 * d + 2 * d) + (v * d) + (3 * d + 1) + (d * cfg["num_fig_types"] + cfg["num_fig_types"]) + (d * 2 + 2) + (d + 1)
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
        self.domains = dom.DomainModel()
        self._vecs = None
        self._follow_move()
        self.train_domains()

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

    def learn(self, path, domain=None, parsed=None):
        """Read one PDF into memory. Reading the same file twice changes nothing."""
        path = Path(path)
        doc = file_id(path)
        old = self.rows("select title from docs where id=?", doc)
        if old:
            if domain:
                self.teach_domain(doc, domain)
            return dict(id=doc, title=old[0]["title"], new=False)
        r = parsed or read_pdf(path, self.home / "figures" / doc)
        with self.lock, self.db:
            self.db.execute("insert into docs(id,file,title,abstract,pages,scanned,domain,taught,added) values(?,?,?,?,?,?,?,?,?)",
                            (doc, path.name, r["title"], r["abstract"], r["pages"], r["scanned"], domain, int(bool(domain)), time.time()))
            for c in r["chunks"]:
                self._add(doc, "text", c["page"], c["page_end"], c["section"], c["text"])
            for f in r["figures"]:
                self._add(doc, "figure", f["page"], f["page"], "", self._figure_text(f), f["image"], f)
        return dict(id=doc, title=r["title"], new=True, pages=r["pages"], figures=len(r["figures"]), scanned=r["scanned"])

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
            with self.lock, self.db:
                self.db.execute(
                    "insert into docs(id,file,title,abstract,pages,scanned,domain,taught,added) values(?,?,?,?,?,?,?,?,?)",
                    (doc, p["url"], p["title"], chunks[0], len(chunks), 0, domain, int(bool(domain)), time.time()),
                )
                for idx, ch in enumerate(chunks, 1):
                    self._add(doc, "text", idx, idx, p["url"], ch)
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

    def research(self, target, domain=None, max_pdfs=5, tell=print):
        """End-to-end research skill: from a topic OR a paper-list PDF, fetch via Apify, download PDFs,
        scan text & cropped diagrams/flowcharts, study figures (when model is loaded), and evaluate.
        """
        target_path = Path(str(target))
        if target_path.is_file() and target_path.suffix.lower() == ".pdf":
            queries = scraper.extract_paper_queries_from_pdf(target_path)
            domain = domain or target_path.stem
            tell(f"Extracted {len(queries)} paper queries/links from {target_path.name}")
        else:
            queries = [str(target)]
        paper_list = target_path.is_file()

        pdf_dir = self.home / "web_pdfs"
        web_docs, pdfs_learned, figures_extracted, missing = 0, 0, 0, []
        known = [d["title"] for d in self.rows("select title from docs")]
        for q in queries:
            if pdfs_learned >= max_pdfs:
                break
            if paper_list and any(scraper.same_title(q, t) for t in known):
                continue  # already learned: no download, no Apify credit
            direct_links = scraper.extract_pdf_links(q, source_url=q if q.startswith(("http://", "https://")) else None)
            if not direct_links and not q.startswith(("http://", "https://")):
                direct_links = scraper.find_paper_pdfs(q)

            got_pdf = False
            for link in direct_links:
                if pdfs_learned >= max_pdfs:
                    break
                fname = scraper.download_pdf(link, pdf_dir)
                if not fname:
                    continue
                fig_dir = self.home / "figures" / file_id(fname)
                try:
                    parsed = read_pdf(fname, fig_dir)
                except Exception:
                    fname.unlink(missing_ok=True)
                    shutil.rmtree(fig_dir, ignore_errors=True)
                    continue
                front = f"{parsed['title']} {parsed['abstract']} " + " ".join(c["text"][:400] for c in parsed["chunks"][:2])
                if not q.startswith(("http://", "https://")) and not scraper.title_matches(q, front):
                    fname.unlink(missing_ok=True)
                    shutil.rmtree(fig_dir, ignore_errors=True)
                    continue
                res = self.learn(fname, domain=domain, parsed=parsed)
                got_pdf = True
                if res.get("new"):
                    pdfs_learned += 1
                    figures_extracted += res.get("figures", 0)
                    tell(f"[PDF] {res['title'][:65]} ({res['pages']}p, {res['figures']} figures)")
                break
            if got_pdf:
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
                    fname = scraper.download_pdf(link, pdf_dir)
                    if not fname:
                        continue
                    fig_dir = self.home / "figures" / file_id(fname)
                    try:
                        parsed = read_pdf(fname, fig_dir)
                    except Exception:
                        fname.unlink(missing_ok=True)
                        shutil.rmtree(fig_dir, ignore_errors=True)
                        continue
                    front = f"{parsed['title']} {parsed['abstract']} " + " ".join(c["text"][:400] for c in parsed["chunks"][:2])
                    if not q.startswith(("http://", "https://")) and not scraper.title_matches(q, front):
                        fname.unlink(missing_ok=True)
                        shutil.rmtree(fig_dir, ignore_errors=True)
                        continue
                    res = self.learn(fname, domain=domain, parsed=parsed)
                    got_pdf = True
                    if res.get("new"):
                        pdfs_learned += 1
                        figures_extracted += res.get("figures", 0)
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
                                    (doc, p["url"], p["title"], chunks[0], len(chunks), 0, domain, int(bool(domain)), time.time()),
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
            queries=len(queries),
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
        skills_md = "\n".join(f"- {s}" for s in SKILLS)
        neural = (
            f"{growth['neural_params']:,} trained neural params (loaded)"
            if growth["neural_loaded"]
            else f"not loaded yet — Kaggle T4 target Stage {growth['stage']} (~{growth['target_neural_params']:,} params, d_model={growth['d_model']}, layers={growth['n_enc']})"
        )
        return (
            f"I am **{NAME}**, built by **{CREATOR}**.\n\n"
            f"**Purpose:** {PURPOSE}\n\n"
            f"**Current stage:** Stage {growth['stage']} ({growth['stage_name']}) — "
            f"{growth['docs']} PDFs learned, {growth['local_params']:,} local domain params, neural model: {neural}.\n\n"
            f"**Core skills:**\n{skills_md}"
        )

    def ask(self, question, docs=None, k=8):
        """-> {answer, sources, figures, doubts}. Every claim carries [n]; doubts lists the sentences that failed the check."""
        growth = self.growth_status()
        src = [] if SELF_RE.search(question) else self.search(question, docs, k)
        if not src:
            if self.brain.can_chat() and (growth["docs"] == 0 or IDENTITY_RE.search(question)):
                answer = self.brain.generate(f"Identity & skills query: {question}")
                if answer:
                    return dict(answer=answer, sources=[], figures=[], doubts=[])
            if IDENTITY_RE.search(question):
                return dict(answer=self._seed_answer(growth), sources=[], figures=[], doubts=[])
            msg = (
                "Nothing in my library yet (Stage 0: Seed — I only know my identity as Pagelvo, built by Raithymon, "
                "my purpose, and my task skills). Run `python brain.py learn <pdf_or_folder>` so I can start learning and growing."
                if growth["docs"] == 0
                else "Nothing in your library matches this question."
            )
            return dict(answer=msg, sources=[], figures=[], doubts=[])

        figures = [r for r in src if r["kind"] == "figure"]
        if not self.brain.can_chat():
            best = "\n\n".join(f"**[{i + 1}] {self.where(r)}**\n\n> {r['text'][:700]}" for i, r in enumerate(src[:4]))
            return dict(
                answer="*Search-only mode: no trained `pagelvo_model.pt` loaded yet (train from scratch with `python train.py --data dataset.zip` on Kaggle T4/CUDA). Best matching passages:*\n\n" + best,
                sources=src,
                figures=figures,
                doubts=[],
            )
        shown = figures[:1]
        top_src = src[:4]
        asked = [t for t in dict.fromkeys(_tokens(question)) if t not in {"much", "many", "used", "evaluate", "find", "does", "make", "give", "tell", "show", "work"}]
        hay_words = set(_tokens(" ".join(f"{r['title']} {r['section']} {r['text'][:700]}" for r in top_src)))
        hits = sum(t in hay_words or (len(t) >= 5 and any(w.startswith(t[:5]) for w in hay_words)) for t in asked)
        if len(asked) >= 3 and hits < max(2, len(asked) * 0.45):
            return dict(answer="The source does not answer this.", sources=src, figures=figures, doubts=[])

        context = "\n\n".join(f"[{i + 1}] {r['text'][:700]}" for i, r in enumerate(top_src))
        prompt = f"{context}\n\nQuestion: {question}\nAnswer from the source and cite it."
        answer = self.brain.generate(prompt, image_path=shown[0]["image"] if shown else None, max_new_tokens=128)
        doubts = check(answer, src) if answer else [("empty", "no answer")]
        if not answer or ("does not answer this" not in answer.lower() and (doubts or not re.search(r"\[\d+\]", answer) or not _is_coherent(answer, top_src))):
            grounded = _best_grounded_answer(question, top_src)
            if grounded:
                answer = grounded
                doubts = check(answer, src)
        return dict(answer=answer, sources=src, figures=figures, doubts=doubts)

    ASPECTS = dict(problem="problem motivation goal", method="method approach design algorithm we propose", data="dataset experiments setup workload measured",
                   results="results show improvement performance accuracy", limits="limitation future work drawback assumption fails")

    def digest(self, doc):
        """One paper as problem / method / data / results / limits, each with its page."""
        d = self.rows("select * from docs where id=?", doc)[0]
        if d["digest"]:
            return json.loads(d["digest"])
        out = {}
        for a, q in self.ASPECTS.items():
            hits = self.search(q, [doc], 2)
            if hits:
                top = hits[0]
                if self.brain.can_chat():
                    txt = self.brain.generate(f"[1] {top['text'][:900]}\n\nQuestion: Summarise the {a} from this paper.\nAnswer from the source and cite it.", max_new_tokens=80)
                    cited_txt = txt if re.search(r"\[\d+\]", txt or "") else f"{txt} [1]."
                    if not txt or "does not answer this" in txt.lower() or check(cited_txt, [top]) or not _is_coherent(txt, [top]):
                        txt = _best_grounded_answer(q, [top], cite=False)
                else:
                    txt = _best_grounded_answer(q, [top], cite=False)
                out[a] = dict(text=txt or top["text"][:240], source=1, page=top["page"])
            else:
                out[a] = dict(text="not stated", source=0, page=1)
        with self.lock, self.db:
            self.db.execute("update docs set digest=? where id=?", (json.dumps(out), doc))
        return out

    def _pick_papers(self, target=None, limit=8):
        """Select distinct papers by domain name, topic search, or library order."""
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
            for h in lim_hits[:1]:
                sent = _best_grounded_answer("limitation failure drawback assumption vulnerability challenge", [h], cite=False)
                if sent and len(_tokens(sent)) >= 5 and not _is_boilerplate(sent) and not any(sent[:40] in x for x in loopholes):
                    idx = len(sources) + 1
                    sources.append(dict(title=p["title"], domain=p["domain"], page=h["page"], kind="excerpt"))
                    loopholes.append(f"{sent.rstrip('.')} [{idx}].")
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
            seen_docs.add(r["doc"])
            sent = _best_grounded_answer(f"{goal} method approach architecture defense", [r], cite=False)
            if sent and len(_tokens(sent)) >= 5 and not _is_boilerplate(sent):
                idx = len(sources) + 1
                sources.append(dict(title=r["title"], domain=r["domain"], page=r["page"], kind="method"))
                approaches.append(f"{sent.rstrip('.')} [{idx}].")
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


def _is_coherent(answer, sources):
    """Reject word-salad, repetitive loops, or fragment answers before returning them."""
    plain = re.sub(r"\[[\d,\s]+\]", "", answer)
    words = re.findall(r"[A-Za-z0-9]{2,}", plain.lower())
    if len(words) < 5:
        return False
    counts = {}
    for w in words:
        if len(w) >= 4 and w not in STOP:
            counts[w] = counts.get(w, 0) + 1
            if counts[w] >= 3:
                return False
    src_words = re.findall(r"[A-Za-z0-9]{2,}", " ".join(r["text"] for r in sources).lower())
    src_bigrams = set(zip(src_words, src_words[1:]))
    ans_bigrams = list(zip(words, words[1:]))
    return not ans_bigrams or sum(bg in src_bigrams for bg in ans_bigrams) >= max(1, len(ans_bigrams) * 0.25)


def _best_grounded_answer(question, sources, cite=True):
    """Pick up to two sentences from retrieved sources that best match question terms."""
    q_toks = set(_tokens(question))
    candidates = []
    for idx, r in enumerate(sources, 1):
        clean = re.sub(r"\s+", " ", r["text"]).strip()
        for s in re.split(r"(?<=[.!?])\s+", clean):
            s = s.strip()
            if len(s.split()) < 6 or len(s) > 320 or s[-1] not in ".!?" or _is_boilerplate(s):
                continue
            s_toks = set(_tokens(s))
            overlap = len(q_toks & s_toks)
            if overlap > 0:
                score = overlap + (0.2 if idx == 1 else 0.0)
                candidates.append((score, -idx, s, idx))
    if not candidates:
        return f"{sources[0]['text'][:280].rsplit('.', 1)[0].strip()} [1]." if cite else sources[0]["text"][:260].rsplit(".", 1)[0].strip() + "."
    candidates.sort(key=lambda x: (-x[0], -x[1]))
    chosen, seen = [], set()
    for _, _, s, idx in candidates:
        if s in seen:
            continue
        seen.add(s)
        chosen.append(f"{s.rstrip('.!?')} [{idx}]." if cite else s)
        if len(chosen) >= 2:
            break
    return " ".join(chosen)


def check(answer, sources):
    """Mechanical fact check: each sentence must cite a source, and its numbers and key words must occur in that source."""
    doubts = []
    body = re.sub(r"([.!?])\s*((?:\[\d+(?:\s*,\s*\d+)*\]\s*)+)", r" \2\1 ", answer)
    for s in re.split(r"(?<=[.!?])\s+(?=[^a-z\s])|\n+", body):
        s = s.strip(" -*#>")
        plain = re.sub(r"\[[\d,\s]+\]", "", s)
        if len(_tokens(plain)) < 4 or s.endswith(":") or re.search(r"inference:|does not cover|not (?:stated|contain|covered|mentioned)", s, re.I):
            continue
        cited = [int(n) - 1 for g in re.findall(r"\[([\d,\s]+)\]", s) for n in re.findall(r"\d+", g)]
        cited = [sources[n] for n in cited if 0 <= n < len(sources)]
        if not cited:
            doubts.append((plain.strip(), "no source given"))
            continue
        text = " ".join(f"{r['text']} {r['section']} {r['title']}" for r in cited).lower().replace(",", "")
        missing = [n for n in re.findall(r"\d+(?:\.\d+)?", plain.replace(",", "")) if not re.search(rf"(?<![\d.]){re.escape(n)}(?!\d)", text)]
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
    cmd, arg = (sys.argv + ["status", ""])[1:3] if len(sys.argv) > 1 else ("status", "")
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
        dom_arg = sys.argv[3] if len(sys.argv) > 3 else None
        max_p = int(sys.argv[4]) if len(sys.argv) > 4 else 5
        rep = lib.research(arg, domain=dom_arg, max_pdfs=max_p)
        g = rep["growth"]
        print(
            f"Research complete: {rep['pdfs_learned']} new PDFs, {rep['web_docs']} web pages, "
            f"{rep['figures_extracted']} figures extracted, {rep['figures_studied']} studied | "
            f"Stage {g['stage']} ({g['stage_name']}), {g['local_params']:,} local params"
        )
    elif cmd == "ask":
        r = lib.ask(arg)
        print(r["answer"], "\n")
        for i, s in enumerate(r["sources"]):
            print(f"[{i + 1}] {lib.where(s)}" + (f"  {s['image']}" if s["kind"] == "figure" else ""))
        for s, why in r["doubts"]:
            print(f"CHECK THIS: {s} ({why})")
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
        for d in lib.rows("select domain, count(*) n from docs group by domain order by n desc"):
            print(f"  {d['domain']}: {d['n']}")
