"""Pagelvo in the browser: ask questions, compare papers, feed the library and watch it grow.

    .venv/bin/python ui.py                              # http://127.0.0.1:7860
    .venv/bin/python ui.py --host 0.0.0.0 --port 8000   # reachable from other machines: there is no password

Needs nothing beyond the standard library. brain.py does all the reading, searching and answering; this file turns its
functions into a small JSON API and serves the one page that uses it. Long operations run in the background (see Jobs).
"""
import argparse
import html
import ipaddress
import json
import multiprocessing
import os
import queue
import re
import secrets
import signal
import socket
import sqlite3
import sys
import tempfile
import threading
import time
import traceback
import uuid
from email.parser import HeaderParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

from brain import CREATOR, NAME, PURPOSE, SKILLS, Library, file_id, learn_files
from domain import NEW
from explain import starters
from model import MODEL_STAGES
from reader import mend
from scraper import get_apify_token

MAX_JSON = 1 << 20          # bytes in a normal request
MAX_UPLOAD = 2 << 30        # bytes in one batch of PDFs
KEEP_JOBS = 20              # finished jobs that can still be looked at


class Fail(Exception):
    """A problem the person can fix. It reaches the page as a sentence with an HTTP status, not as a stack trace."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def field(body, key, most, required=None):
    """A trimmed text field. `required` is what to tell the person when it is empty."""
    value = body.get(key)
    value = value.strip().encode("utf-8", "ignore").decode() if isinstance(value, str) else ""     # half an emoji cannot be stored
    if required and not value:
        raise Fail(400, required)
    if len(value) > most:
        raise Fail(400, f"Keep the {key} under {most:,} characters.")
    return value


def number(body, key, low, high, default):
    try:
        return max(low, min(high, int(body.get(key) or default)))
    except (TypeError, ValueError, OverflowError):
        raise Fail(400, f"{key} has to be a whole number.") from None


# ---------------------------------------------------------------- background work

class Jobs:
    """Long operations, one at a time and in order, so that two of them never rewrite the library or the domain model at once."""

    def __init__(self):
        self.all = {}
        self.waiting = queue.Queue()
        threading.Thread(target=self._work, name="jobs", daemon=True).start()

    def start(self, kind, title, work):
        """Queue work(tell) and return at once. Every tell(line) shows up on the page while the job runs."""
        job = dict(id=uuid.uuid4().hex[:12], kind=kind, title=title, status="queued", log=[], result=None, error=None, started=None, ended=None)
        for old in [j["id"] for j in list(self.all.values()) if j["ended"]][:-KEEP_JOBS]:
            del self.all[old]
        self.all[job["id"]] = job
        self.waiting.put((job, work))
        return self.view(job)

    def _work(self):
        while True:
            job, work = self.waiting.get()
            job.update(status="running", started=time.time())
            try:
                job["result"], status = work(lambda line: job["log"].append(str(line))), "done"
            except Exception as e:
                traceback.print_exc()
                job["error"], status = str(e) or type(e).__name__, "error"
            job.update(status=status, ended=time.time())    # last, so whoever sees the end also sees the result

    def busy(self):
        return any(not j["ended"] for j in list(self.all.values()))

    @staticmethod
    def view(job, since=0):
        state = dict(job)       # copied before the log is read: a job seen as finished then never lacks its last lines
        lines = job["log"][since:]
        state.update(log=lines, next=since + len(lines), seconds=round((state["ended"] or time.time()) - state["started"]) if state["started"] else 0)
        return state


# ---------------------------------------------------------------- saved chats

UNFINISHED = re.compile(r"(?<=[.!?])\s+[^.!?]*\b(?:includes?|the|an?|of|and|or|to|in|for|with|by|from|that|which|is|are|as|on|at|we|our|its?|their|this|these)$")       # "It includes": the caption went on in another column


class Chats:
    """Every conversation with its answers. They have a file of their own, so nothing done to a chat can harm the library."""

    def __init__(self, path):
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            create table if not exists chats (id text primary key, title text not null, used real not null);
            create table if not exists turns (id integer primary key, chat text not null, question text not null, scope text not null, files text not null, reply text not null, focus text not null);
            create index if not exists turns_by_chat on turns (chat);""")

    def _rows(self, sql, *args):
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args)]

    def _write(self, *steps):
        with self.lock, self.db:
            return [self.db.execute(sql, args).rowcount for sql, *args in steps]

    def all(self):
        return self._rows("select id, title, used from chats order by used desc")

    def turns(self, chat):
        return [dict(question=t["question"], **{k: json.loads(t[k]) for k in ("scope", "files", "reply")}) for t in self._rows("select * from turns where chat=? order by id", chat)]

    def focus(self, chat):
        """What the last answer was about, so that "why?" is understood."""
        last = self._rows("select focus from turns where chat=? order by id desc limit 1", chat)
        return json.loads(last[0]["focus"]) if last else None

    def add(self, chat, question, scope, files, reply, focus):
        """Save one question with its answer, in a new chat when there is none yet. -> {id, title, used}"""
        known = self._rows("select id, title from chats where id=?", chat)
        title = re.sub(r"\s+", " ", question).strip(" .?!")
        title = title if len(title) <= 60 else title[:60].rsplit(" ", 1)[0] + "…"
        chat = (known[0] if known else dict(id=uuid.uuid4().hex[:12], title=title[:1].upper() + title[1:] or "New chat")) | dict(used=time.time())
        self._write(("insert into chats values (?,?,?) on conflict (id) do update set used=excluded.used", chat["id"], chat["title"], chat["used"]),
                    ("insert into turns (chat, question, scope, files, reply, focus) values (?,?,?,?,?,?)", chat["id"], question, *map(json.dumps, (scope, files, reply, focus))))
        return chat

    def rename(self, chat, title):
        return self._write(("update chats set title=? where id=?", title, chat))[0]

    def delete(self, chat):
        return self._write(("delete from turns where chat=?", chat), ("delete from chats where id=?", chat))[1]


def passage(text, quotes):
    """A passage cut into [quoted in the answer?, text] pieces, so that the page can mark what was used."""
    text, marks = " ".join(mend(text).split()), []
    for quote in quotes:
        quote = " ".join(mend(quote).split())
        at = text.find(quote)
        end = at + len(quote)
        if at < 0:          # a footnote number was taken out of the sentence: its two ends are enough to find it again
            at = text.find(quote[:32])
            end = text.find(quote[-24:], at) + 24
            if at >= 0 and not at + 24 < end < at + len(quote) + 60:       # or it goes on after the page break
                end = at + len(os.path.commonprefix([text[at:], quote]))
            if at < 0 or end < at + 24:
                continue
        marks.append((at, end))
    out, last = [], 0
    for at, end in sorted(marks):
        if out and end > last and not text[last:at].strip():       # two used sentences in a row are one marked stretch
            out[-1][1] += text[last:end]
            last = end
        elif end > last:
            out += [[False, text[last:max(at, last)]], [True, text[max(at, last):end]]]
            last = end
    return [p for p in out + [[False, text[last:]]] if p[1].strip()]


# ---------------------------------------------------------------- uploads

class Form:
    """A multipart form read part by part. PDFs go straight to disk: a scanned book can be larger than the free memory."""

    def __init__(self, stream, size, boundary):
        if not boundary:
            raise Fail(400, "The form has no boundary.")
        self.stream, self.left, self.buf = stream, size, b"\r\n"
        self.mark = b"\r\n--" + boundary.encode()

    def _more(self):
        data = self.stream.read(min(self.left, 1 << 18))
        if not data:
            raise Fail(400, "The upload was cut off. Try again.")
        self.left -= len(data)
        self.buf += data

    def _until(self, mark, write):
        """Hand everything before the next mark to write, then step over the mark."""
        while (at := self.buf.find(mark)) < 0:
            safe = max(0, len(self.buf) - len(mark) + 1)        # the mark may be split between two reads
            write(self.buf[:safe])
            self.buf = self.buf[safe:]
            self._more()
        write(self.buf[:at])
        self.buf = self.buf[at + len(mark):]

    def _text(self, mark, most=1 << 16):
        data = bytearray()

        def write(part):
            data.extend(part)
            if len(data) > most:
                raise Fail(400, "A field in the form is too long.")
        self._until(mark, write)
        return data.decode("utf-8", "replace")

    def read(self, folder):
        """-> (text fields, paths of the PDFs saved below folder)."""
        fields, files, refused = {}, [], []
        self._until(self.mark, lambda _: None)
        while True:
            while len(self.buf) < 2:
                self._more()
            if self.buf[:2] == b"--":
                break
            head = HeaderParser().parsestr(self._text(b"\r\n\r\n").lstrip())
            name, filename = (head.get_param(k, header="content-disposition") for k in ("name", "filename"))
            if filename:
                path = self._save(filename, folder)
                files.append(path) if path else refused.append(filename)
            else:
                fields[name] = self._text(self.mark) if filename is None else self._until(self.mark, lambda _: None)
        while self.left:        # nothing unread may stay on the connection
            self._more()
            self.buf = b""
        if refused:
            raise Fail(400, f"Not a PDF: {', '.join(refused)}")
        return fields, files

    def _save(self, filename, folder):
        """Store one PDF as uploads/<paper id>/<its own name>.pdf, or return None when it is something else.

        The id comes from the content, as in library/figures: the same file is never kept twice, two files with one name
        never collide, and the name survives, because research() turns it into the domain of a reading list.
        """
        folder.mkdir(parents=True, exist_ok=True)
        fd, part = tempfile.mkstemp(dir=folder, prefix=".part-")
        part = Path(part)
        try:
            with os.fdopen(fd, "wb") as out:
                self._until(self.mark, out.write)
            with part.open("rb") as f:
                if b"%PDF" not in f.read(1024):
                    return None
            stem = Path(re.split(r"[\\/]", filename)[-1]).stem
            stem = re.sub(r'[\x00-\x1f\x7f<>:"|?*]+', "_", stem).strip(" .").encode()[:180].decode("utf-8", "ignore") or "paper"
            path = folder / file_id(part) / f"{stem}.pdf"
            path.parent.mkdir(exist_ok=True)
            part.replace(path)
            return path
        finally:
            part.unlink(missing_ok=True)


# ---------------------------------------------------------------- the API

class Api:
    """One method per address: get_status answers GET /api/status, post_ask answers POST /api/ask."""

    UPLOADS = ("learn", "research")     # the only two that accept files

    def __init__(self, lib):
        self.lib, self.jobs, self.chats = lib, Jobs(), Chats(lib.home / "chats.db")
        self.figures, self.uploads = lib.home / "figures", lib.home / "uploads"

    # ---- looking

    def get_status(self, _):
        lib = self.lib
        return dict(
            name=NAME, creator=CREATOR, purpose=PURPOSE, skills=SKILLS,
            growth=lib.growth_status(),
            stages=[s[1] for s in MODEL_STAGES],
            neural=lib.brain.info(),
            tested=lib.report.get("tested"),
            correct=lib.report.get("correct"),
            domains=lib.rows("select coalesce(domain,?) name, count(*) docs from docs group by 1 order by 2 desc, 1", NEW),
            history=lib.growth_history(12),
            web_search=bool(get_apify_token()),
            starters=starters(lib),
        )

    def get_docs(self, _):
        return dict(docs=self.lib.rows("select id, title, file, pages, taught, coalesce(domain,?) domain from docs order by added desc, title", NEW))

    def get_digest(self, args):
        doc = self._paper(args)
        figures = self.lib.rows("select id,doc,page,image,meta from items where doc=? and kind='figure' order by page, id", doc["id"])
        return doc | dict(digest=self.lib.digest(doc["id"]), figures=[self._figure(f) for f in figures])

    def get_figure(self, args):
        """A cropped figure. Whatever the path says, only a PNG that really lies inside library/figures is served."""
        root = self.figures.resolve()
        try:
            file = (root / args.get("path", "")).resolve()
        except (OSError, ValueError):
            file = root
        if not file.is_relative_to(root) or file.suffix != ".png":
            raise Fail(403, "Only figures from the library are served here.")
        if not file.is_file():
            raise Fail(404, "This figure is not on disk any more.")
        return file

    def get_chats(self, _):
        return dict(chats=self.chats.all())

    def get_chat(self, args):
        chat = field(args, "id", 32)
        found = [c for c in self.chats.all() if c["id"] == chat]
        if not found:
            raise Fail(404, "This chat was deleted.")
        return found[0] | dict(turns=self.chats.turns(chat))

    def get_jobs(self, _):
        return dict(jobs=[self.jobs.view(j) | dict(log=[]) for j in list(self.jobs.all.values())])

    def get_job(self, args):
        job = self.jobs.all.get(args.get("id"))
        if not job:
            raise Fail(404, "This job is gone. Pagelvo was restarted.")
        return self.jobs.view(job, number(args, "since", 0, 1 << 31, 0))

    # ---- asking

    def post_ask(self, body):
        question, docs, chat = field(body, "question", 2000, "Write a question first."), self._scope(body), field(body, "chat", 32)
        r = self.lib.ask(question, docs=docs, before=self.chats.focus(chat))
        reply = dict(
            answer=r["answer"],
            note=r.get("note"),
            sources=[self._source(s, r.get("quotes", {}).get(n, [])) for n, s in enumerate(r["sources"], 1)],
            figures=[self._figure(f) for f in r["figures"]],
            doubts=[dict(sentence=sentence, reason=reason) for sentence, reason in r["doubts"]],
            next=r.get("next", []),
        )
        scope = dict(doc=field(body, "doc", 64), docs=docs if body.get("docs") else [], domain=field(body, "domain", 120))
        scope["label"] = f"{len(docs)} papers" if scope["docs"] else self._paper(body)["title"] if scope["doc"] else scope["domain"]
        files = body.get("files") if isinstance(body.get("files"), list) else []
        return reply | dict(chat=self.chats.add(chat, question, scope, [str(name)[:200] for name in files[:20]], reply, r.get("focus")))

    def _source(self, s, quotes):
        """A cited passage for the page. A figure is told by its caption and by the authors, not by Pagelvo's own guess about it."""
        figure = self._figure(s) if s["kind"] == "figure" else None
        parts = [[True, figure["caption"] or figure["name"]]] + [[False, x] for x in figure["said"]] if figure else passage(s["text"], quotes)
        return {k: s[k] for k in ("id", "doc", "kind", "page", "page_end", "section", "title", "domain", "score")} | dict(where=self.lib.where(s), parts=parts, figure=figure)

    def post_rename(self, body):
        if not self.chats.rename(field(body, "id", 32), field(body, "title", 120, "Write a name first.")):
            raise Fail(404, "This chat was deleted.")
        return dict(ok=True)

    def post_delete(self, body):
        self.chats.delete(field(body, "id", 32))
        return dict(ok=True)

    def post_gaps(self, body):
        return self.lib.gaps(field(body, "target", 500) or None, limit=number(body, "limit", 4, 12, 8))

    def post_plan(self, body):
        return self.lib.plan(field(body, "goal", 500, "Describe a goal first."), limit=number(body, "limit", 4, 12, 6))

    def post_deep(self, body):
        return self.lib.deep_research(field(body, "target", 500) or None, limit=number(body, "limit", 4, 12, 8))

    def post_timeline(self, body):
        return self.lib.sector_timeline(field(body, "sector", 500, "Enter a sector or topic first (e.g. transformers)."), limit=number(body, "limit", 4, 20, 12))

    def post_live(self, body):
        sector = field(body, "sector", 500) or "artificial intelligence"
        max_p = number(body, "max_papers", 1, 10, 4)
        max_n = number(body, "max_news", 0, 8, 3)
        return self._start("live", f"Syncing live AI papers & news: {sector}",
                           lambda tell: self.lib.live_sync(sector, max_papers=max_p, max_news=max_n, tell=tell))

    def _scope(self, body):
        """The papers a question is limited to: one paper, the ones that were just added, one domain, or None for the whole library."""
        doc, domain = field(body, "doc", 64), field(body, "domain", 120)
        if isinstance(body.get("docs"), list) and body["docs"]:
            return [self._paper(dict(doc=one))["id"] for one in body["docs"][:50]]
        if doc:
            return [self._paper(body)["id"]]
        if not domain:
            return None
        docs = [d["id"] for d in self.lib.rows("select id from docs where coalesce(domain,?)=?", NEW, domain)]
        if not docs:        # ask() reads an empty list as "search everything"
            raise Fail(404, f"No paper is filed under {domain} any more.")
        return docs

    def _paper(self, args):
        found = self.lib.rows("select id, title, file, pages, coalesce(domain,?) domain from docs where id=?", NEW, field(args, "doc", 64, "Choose a paper first."))
        if not found:
            raise Fail(404, "This paper is not in the library any more.")
        return found[0]

    @staticmethod
    def _figure(r):
        m = r["meta"] if isinstance(r["meta"], dict) else json.loads(r["meta"])
        return dict(id=r["id"], doc=r["doc"], page=r["page"], title=r.get("title"), name=f"{m['kind']} {m['number']}".strip(), caption=UNFINISHED.sub("", mend(m["caption"])),
                    said=[mend(x["text"]) for x in m["mentions"][:3]], summary=(m.get("analysis") or {}).get("summary"), src="/api/figure?path=" + quote(f"{r['doc']}/{Path(r['image']).name}"))

    # ---- teaching

    def post_note(self, body):
        note = field(body, "text", 4000, "Write the note first.")
        self.lib.note(note, self._paper(body)["id"] if body.get("doc") else None)
        if not self.jobs.busy():        # otherwise the running job does this at its end
            self.lib.index()
        return dict(ok=True)

    def post_domain(self, body):
        self.lib.teach_domain(self._paper(body)["id"], field(body, "domain", 80, "Write a domain first."))
        return dict(ok=True)

    def post_forget(self, body):
        self.lib.forget(self._paper(body)["id"])
        return dict(ok=True)

    def post_learn(self, body, files):
        if not files:
            raise Fail(400, "Choose at least one PDF.")
        domain = field(body, "domain", 80) or None
        return self._start("learn", f"Learning {files[0].name if len(files) == 1 else f'{len(files)} PDFs'}", lambda tell: self._learn(files, domain, tell))

    def post_research(self, body, files):
        domain, most = field(body, "domain", 80) or None, number(body, "max_pdfs", 1, 25, 5)
        target = files[0] if files else field(body, "target", 500, "Add a reading list, or write a topic or URL.")
        if not files and Path(target).is_file():
            raise Fail(400, "Upload the PDF itself instead of typing its path.")
        return self._start("research", f"Researching {files[0].name if files else target}",
                           lambda tell: self.lib.research(target, domain=domain, max_pdfs=most, tell=tell))

    def post_study(self, _):
        return self._start("study", "Studying figures", self._study)

    def post_evaluate(self, _):
        return self._start("evaluate", "Evaluating", self._evaluate)

    def _start(self, kind, title, work):
        def run(tell):
            try:
                return work(tell)
            except Exception:
                self.lib.index()        # what was learned before the failure must still be found by meaning
                raise
        return self.jobs.start(kind, title, run)

    def _learn(self, files, domain, tell):
        def progress(line):
            tell(line)
            if line.startswith(f"[{len(files)}/{len(files)}]"):
                tell("Indexing passages, retraining the domain model and evaluating")
        ids = {path: file_id(path) for path in files}
        known = {d["id"] for d in self.lib.rows("select id from docs")}
        learn_files(self.lib, [(path, domain) for path in files], tell=progress)
        now = {d["id"]: d for d in self.lib.rows("select id, title from docs")}
        new = {i for i in ids.values() if i in now and i not in known}
        figures = self.lib.rows("select doc, count(*) n from items where kind='figure' group by doc")
        return dict(pdfs_learned=len(new), figures_extracted=sum(f["n"] for f in figures if f["doc"] in new), figures_studied=0,
                    docs=[now[i] for i in dict.fromkeys(ids.values()) if i in now], already_known=len(set(ids.values()) & known), unreadable=[path.name for path, i in ids.items() if i not in now])

    def _study(self, tell):
        studied = self.lib.study(tell=lambda i, n, what: tell(f"[Study {i + 1}/{n}] {what}"))
        tell("Indexing figures and evaluating")
        self.lib.index()
        self.lib.evaluate()
        return dict(figures_studied=studied)

    def _evaluate(self, tell):
        def last():
            return [e["id"] for e in self.lib.growth_history(1)]
        tell("Testing domain recognition and retrieval. Changed labels retrain the domain model first, which can take a minute")
        before = last()
        self.lib.index()        # no work unless a new checkpoint was put in place, and then retrieval depends on it
        g = self.lib.evaluate()
        return dict(domain_acc=g["domain_acc"], retrieval_acc=g["retrieval_acc"], changed=last() != before)


# ---------------------------------------------------------------- the server

def is_loopback(host):
    try:
        return host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class Server(ThreadingHTTPServer):
    api = None

    def __init__(self, host, port):
        self.address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
        super().__init__((host, port), Handler)
        self.private = is_loopback(self.server_address[0])

    def handle_error(self, request, client_address):
        if not isinstance(sys.exception(), (ConnectionError, TimeoutError)):      # a closed tab is not an error
            super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"       # keeps connections open: one paper can show a hundred figures
    disable_nagle_algorithm = True
    timeout = 120                       # an idle or stalled connection gives its thread back
    server_version, sys_version = NAME, ""

    def do_GET(self):
        self._answer("get")

    def do_POST(self):
        self._answer("post")

    def _answer(self, method):
        try:
            self._check_caller()
            path, _, query = self.path.partition("?")
            if method == "get" and path == "/":
                return self._page()
            name = re.fullmatch(r"/api/([a-z]+)", path)
            action = name and getattr(self.server.api, f"{method}_{name[1]}", None)
            if not action:
                raise Fail(404, "There is nothing at this address.")
            if method == "get":
                result = action({k: v[-1] for k, v in parse_qs(query).items()})
            else:
                body, files = self._body(name[1] in Api.UPLOADS)
                result = action(body, files) if name[1] in Api.UPLOADS else action(body)
            if isinstance(result, Path):
                self._send(200, "image/png", result.read_bytes(), {"Cache-Control": "private, max-age=3600"})
            else:
                self._json(200, result)
        except Fail as e:
            self.close_connection = True        # part of the request may still be unread
            self._json(e.status, dict(error=str(e)))
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except Exception as e:
            traceback.print_exc()
            self.close_connection = True
            self._json(500, dict(error=f"{type(e).__name__}: {e}"))

    def _check_caller(self):
        """Another website open in the same browser must not read or change this library.

        The Origin check stops requests sent from other pages. The Host check stops a foreign domain that was pointed at
        this computer; it only makes sense while the server is private, because on a network any host name can be right.
        """
        host, origin = self.headers.get("Host", ""), self.headers.get("Origin")
        try:
            known = not self.server.private or is_loopback(urlsplit(f"//{host}").hostname)
            own = not origin or urlsplit(origin).netloc == host
        except ValueError:      # not an address at all
            known = own = False
        if not (known and own):
            raise Fail(403, "Requests from other sites are not accepted.")

    def _body(self, uploads):
        """-> (fields, files) from JSON, or from a form where files are allowed."""
        if self.headers.get("Transfer-Encoding"):
            raise Fail(411, "Send the request with a Content-Length.")
        size = number(self.headers, "Content-Length", 0, 1 << 62, 0)
        form = uploads and self.headers.get_content_type() == "multipart/form-data"
        if size > (MAX_UPLOAD if form else MAX_JSON):
            raise Fail(413, f"That is too much at once. The limit is {MAX_UPLOAD >> 30} GB per upload.")
        if form:
            return Form(self.rfile, size, self.headers.get_boundary()).read(self.server.api.uploads)
        try:
            body = json.loads(self.rfile.read(size) or "{}")
        except ValueError:
            raise Fail(400, "The request is not valid JSON.") from None
        if not isinstance(body, dict):
            raise Fail(400, "The request has to be a JSON object.")
        return body, []

    def _page(self):
        nonce = secrets.token_urlsafe(16)       # only the script and style of this very page may run, whatever a paper contains
        page = PAGE.replace("{{nonce}}", nonce).replace("{{name}}", html.escape(NAME)).replace("{{creator}}", html.escape(CREATOR)).replace("{{upload}}", str(MAX_UPLOAD - MAX_JSON))
        self._send(200, "text/html; charset=utf-8", page.encode(), {"Content-Security-Policy": (
            f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; img-src 'self' data:; connect-src 'self'; "
            "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")})

    def _json(self, status, payload):
        self._send(status, "application/json", json.dumps(payload).encode())

    def _send(self, status, kind, data, headers=None):
        self.send_response(status)
        every = {"Content-Type": kind, "Content-Length": len(data), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                 "Referrer-Policy": "no-referrer", "Cross-Origin-Resource-Policy": "same-origin"}
        for key, value in (every | (headers or {})).items():
            self.send_header(key, str(value))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def log_request(self, code="-", size="-"):
        if int(code) >= 400:        # the page polls while a job runs: only failures are worth a line
            super().log_request(code, size)

    def log_error(self, message, *args):
        if not (args and isinstance(args[0], TimeoutError)):     # a tab that sits idle is not a failure
            super().log_error(message, *args)


# ---------------------------------------------------------------- the page

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{name}}</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='8' fill='%2318181B'/%3E%3Cpath d='M11 24V8h6.5a5 5 0 0 1 0 10H11' fill='none' stroke='%23FAFAFA' stroke-width='3'/%3E%3C/svg%3E">
<script nonce="{{nonce}}">
  /* Before the first paint, so that neither the colours nor the sidebar jump. */
  document.documentElement.dataset.theme = "light";
  try {
    document.documentElement.dataset.theme = localStorage.getItem("pagelvo-theme") || "light";
    if (localStorage.getItem("pagelvo-side") === "closed") document.documentElement.classList.add("side-closed");
  } catch { /* private window: the defaults */ }
</script>
<style nonce="{{nonce}}">
/* Where Helvetica Neue is not installed, its free clone takes its place, moved to the same height in the line. */
@font-face { font-family: "Nimbus Sans Aligned"; font-weight: 400; src: local("Nimbus Sans Regular"), local("NimbusSans-Regular"); ascent-override: 95.2%; descent-override: 21.3%; line-gap-override: 0%; }
@font-face { font-family: "Nimbus Sans Aligned"; font-weight: 700; src: local("Nimbus Sans Bold"), local("NimbusSans-Bold"); ascent-override: 95.2%; descent-override: 21.3%; line-gap-override: 0%; }
:root {
  color-scheme: light;
  --canvas: #FAFAFA; --surface: #FFFFFF; --side: #F4F4F5; --ink: #18181B; --muted: #71717A; --line: #E4E4E7; --hover: #F4F4F5; --press: #E9E9EC;
  --accent: #3F6B57; --wash: #EBF1ED; --mark: #FBF0B9; --warn: #85601A; --bad: #A33B3B;
  --lift: 0 1px 2px rgb(24 24 27 / .04), 0 6px 24px rgb(24 24 27 / .05);
  --float: 0 0 0 1px rgb(24 24 27 / .04), 0 8px 32px rgb(24 24 27 / .14);
  --sans: "Helvetica Neue", "Nimbus Sans Aligned", Helvetica, Arial, sans-serif;      /* Nimbus Sans: the free Helvetica of most Linux systems */
  --glide: .26s cubic-bezier(.3, .7, .2, 1);
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --canvas: #0F0F12; --surface: #18181B; --side: #131316; --ink: #EDEDF0; --muted: #A1A1AA; --line: #27272A; --hover: #202024; --press: #2A2A2F;
  --accent: #8FBBA5; --wash: #1C2A24; --mark: #4B431C; --warn: #D8B46E; --bad: #E39B9B;
  --lift: 0 1px 2px rgb(0 0 0 / .3); --float: 0 0 0 1px #2E2E33, 0 12px 40px rgb(0 0 0 / .55);
}

/* ---- basics */
* { box-sizing: border-box; scrollbar-width: thin; scrollbar-color: var(--line) transparent; }
[hidden] { display: none !important; }
html { -webkit-text-size-adjust: 100%; }
body { margin: 0; height: 100dvh; overflow: hidden; display: grid; grid-template-columns: 264px minmax(0, 1fr) 0; transition: grid-template-columns var(--glide); background: var(--canvas); color: var(--ink); font: 400 14px/1.5 var(--sans); font-variant-numeric: tabular-nums; -webkit-font-smoothing: antialiased; }
.side-closed body { grid-template-columns: 0 minmax(0, 1fr) 0; }
body.sources-open { grid-template-columns: 264px minmax(0, 1fr) 400px; }
.side-closed body.sources-open { grid-template-columns: 0 minmax(0, 1fr) 400px; }
h1, h2, h3, p, ul, ol, dl, dd, figure { margin: 0; padding: 0; font-size: inherit; font-weight: inherit; }
ul, ol { list-style: none; }
h1 { font-size: 30px; font-weight: 500; line-height: 1.2; letter-spacing: -.022em; text-wrap: balance; }
button, input, select, textarea { margin: 0; font: inherit; color: inherit; letter-spacing: inherit; }
button, select, summary, input[type="range"] { cursor: pointer; }
button { background: none; border: 0; padding: 0; text-align: inherit; }
summary { list-style: none; }
summary::-webkit-details-marker { display: none; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
::placeholder { color: var(--muted); opacity: 1; }
::-webkit-calendar-picker-indicator { display: none !important; }        /* the arrow Chrome adds to fields with suggestions */
a { color: inherit; }
.icon { flex: none; width: 18px; height: 18px; fill: none; stroke: currentColor; stroke-width: 1.7; stroke-linecap: round; stroke-linejoin: round; }
.lede { margin-top: 10px; max-width: 62ch; font-size: 16px; color: var(--muted); text-wrap: pretty; }
.space { flex: 1; }
.unseen { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }

/* ---- controls */
.primary, .plain, .ghost { height: 34px; border-radius: 10px; padding: 0 14px; font-weight: 500; white-space: nowrap; }
.primary { background: var(--ink); color: var(--canvas); }
.primary:hover { background: color-mix(in srgb, var(--ink) 86%, var(--canvas)); }
.plain { border: 1px solid var(--line); background: var(--surface); }
.ghost { padding: 0 10px; color: var(--muted); }
.plain:hover, .ghost:hover { background: var(--hover); color: var(--ink); }
.danger { background: var(--bad); color: var(--surface); }
.danger:hover { background: color-mix(in srgb, var(--bad) 86%, var(--ink)); }
button:disabled { opacity: .4; cursor: default; }
.tool { flex: none; width: 32px; height: 32px; display: inline-grid; place-items: center; border-radius: 9px; color: var(--muted); }
.tool:hover { background: var(--press); color: var(--ink); }
select { appearance: none; border: 0; background-color: transparent; text-overflow: ellipsis; field-sizing: content; }
select.plain, select.ghost { padding-right: 26px; background-repeat: no-repeat; background-size: 4px 4px; background-position: calc(100% - 14px) 55%, calc(100% - 10px) 55%;
  background-image: linear-gradient(45deg, transparent 50%, var(--muted) 50%), linear-gradient(-45deg, transparent 50%, var(--muted) 50%); }
option { background: var(--surface); color: var(--ink); }
.input { height: 34px; border: 1px solid var(--line); border-radius: 10px; background: var(--surface); padding: 0 12px; min-width: 0; }
.input:disabled { background: var(--canvas); }
.input:focus, .composer:focus-within, .bar:focus-within { border-color: color-mix(in srgb, var(--muted) 38%, var(--line)); outline: 0; }
.segmented { display: inline-flex; padding: 3px; border-radius: 12px; background: var(--press); }
.segmented label { position: relative; }
.segmented input { position: absolute; inset: 0; width: 100%; height: 100%; margin: 0; opacity: 0; cursor: pointer; }
.segmented span { display: block; padding: 5px 14px; border-radius: 9px; color: var(--muted); }
.segmented input:checked + span { background: var(--surface); color: var(--ink); box-shadow: 0 1px 2px rgb(24 24 27 / .1); }
.segmented input:focus-visible + span { outline: 2px solid var(--accent); }

/* ---- sidebar */
.side { grid-column: 1; min-width: 0; overflow: hidden; background: var(--side); --muted: #696972; --hover: var(--press); }
:root[data-theme="dark"] .side { --muted: #A1A1AA; }
.side-in { width: 264px; height: 100%; display: flex; flex-direction: column; border-right: 1px solid var(--line); transition: transform var(--glide), visibility .26s; }
.side-closed .side-in { transform: translateX(-100%); visibility: hidden; }
.brand { display: flex; align-items: center; justify-content: space-between; padding: 14px 10px 10px 18px; }
.brand strong { display: block; font-size: 17px; font-weight: 600; line-height: 1.25; letter-spacing: -.015em; }
.brand span { display: block; font-size: 12px; line-height: 1.4; color: var(--muted); }
.menu { display: grid; gap: 1px; padding: 0 8px; }
.menu a, .menu button { display: flex; align-items: center; gap: 11px; height: 36px; padding: 0 10px; border-radius: 10px; color: var(--ink); text-decoration: none; }
.menu a .icon, .menu button .icon { color: var(--muted); }
.menu a:hover, .menu button:hover { background: var(--hover); }
.menu a[aria-current] { background: var(--hover); font-weight: 500; }
.menu a[aria-current] .icon { color: var(--ink); }
nav.menu { margin-top: 1px; }
.browse { flex: 1; min-height: 0; margin-top: 10px; padding: 6px 8px 16px; overflow-y: auto; border-top: 1px solid transparent; }
.browse.scrolled { border-top-color: var(--line); }
.browse h2, .domains summary { padding: 12px 10px 5px; font-size: 12px; color: var(--muted); }
.domains summary { display: flex; align-items: center; gap: 6px; }
.domains summary:hover { color: var(--ink); }
.domains summary .icon { width: 13px; height: 13px; transition: transform .16s; }
.domains[open] summary .icon { transform: rotate(90deg); }
.domains summary b { margin-left: auto; max-width: 130px; font-weight: 400; color: var(--ink); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.pills { display: flex; flex-wrap: wrap; gap: 5px; padding: 4px 10px 8px; }
.pill { max-width: 100%; display: inline-flex; gap: 6px; align-items: baseline; padding: 3px 9px; border: 1px solid var(--line); border-radius: 99px; font-size: 12.5px; background: var(--surface); overflow-wrap: anywhere; }
.pill:hover { background: var(--hover); }
.pill span { font-size: 12px; color: var(--muted); }
.pill[aria-pressed="true"] { background: var(--ink); border-color: var(--ink); color: var(--canvas); }
.pill[aria-pressed="true"] span { color: inherit; opacity: .65; }
.chat { position: relative; display: flex; align-items: center; border-radius: 10px; }
.chat a { flex: 1; min-width: 0; padding: 7px 10px; border-radius: 10px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; text-decoration: none; }
.chat:hover, .chat:focus-within, .chat.on { background: var(--hover); }
.chat .tool { display: none; width: 28px; height: 28px; margin-right: 4px; }
.chat:hover .tool, .chat:focus-within .tool, .chat.on .tool { display: inline-grid; }
.quiet { padding: 6px 10px; font-size: 13px; color: var(--muted); }
.foot { display: grid; gap: 10px; padding: 12px 10px 14px 18px; border-top: 1px solid var(--line); }
.foot > div { display: flex; align-items: center; justify-content: space-between; }
.badge { font-size: 13px; line-height: 1.45; }
.badge span { display: block; }
.badge span + span { font-size: 12px; color: var(--muted); }
.vitals { display: grid; grid-template-columns: 1fr 1fr; gap: 6px 12px; padding-right: 8px; font-size: 12px; line-height: 1.35; }
.vitals dt { color: var(--muted); }
.vitals dd { font-size: 13px; }

/* ---- main area */
main { grid-column: 2; display: flex; flex-direction: column; min-width: 0; height: 100dvh; }
.topbar { flex: none; display: flex; align-items: center; gap: 4px; height: 52px; padding: 0 12px; }
.topbar .when-closed { display: none; }
.side-closed .topbar .when-closed { display: inline-grid; }
#here { min-width: 0; display: flex; align-items: center; gap: 5px; max-width: 520px; height: 32px; padding: 0 8px; border-radius: 9px; font-size: 14px; color: var(--ink); }
#here span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
#here .icon { width: 14px; height: 14px; color: var(--muted); }
#here:not(:disabled):hover { background: var(--hover); }
#here:disabled { opacity: 1; cursor: default; }
#here:disabled .icon { display: none; }
.view { flex: 1; min-height: 0; overflow-y: auto; scrollbar-gutter: stable both-edges; display: flex; flex-direction: column; padding: 28px 32px 72px; }
.column { width: 100%; max-width: 860px; margin-inline: auto; }
.column.wide { max-width: 1100px; }

/* ---- ask */
#view-ask { padding-top: 0; padding-bottom: 0; scroll-padding: 8px 0 170px; }        /* nothing that is jumped to may end up behind the question field */
#view-ask .column { max-width: 768px; }
#welcome { text-align: center; }
#welcome .lede { margin-inline: auto; text-wrap: balance; }
#view-ask.empty { justify-content: center; padding-bottom: 9vh; }
#view-ask.empty #stream { display: none; }
#view-ask.empty .dock { position: static; padding: 28px 0 0; background: none; }
#view-ask:not(.empty) :is(#welcome, #starters) { display: none; }
#starters { display: flex; flex-wrap: wrap; justify-content: center; gap: 8px; margin-top: 18px; }
#starters button { max-width: 100%; padding: 8px 14px; border: 1px solid var(--line); border-radius: 99px; background: var(--surface); color: var(--muted); font-size: 13.5px; overflow-wrap: anywhere; }
#starters button:hover { color: var(--ink); background: var(--hover); }
#stream { flex: 1; padding-top: 8px; }
.turn { padding-bottom: 36px; scroll-margin-top: 8px; }
.turn:last-child { min-height: calc(100dvh - 190px); }        /* the newest question can always sit at the top, with its answer below it */
.said { display: flex; flex-direction: column; align-items: flex-end; gap: 6px; }
.bubble { max-width: min(560px, 86%); padding: 10px 16px; border-radius: 20px; background: var(--press); font-size: 16px; line-height: 1.5; overflow-wrap: anywhere; white-space: pre-line; }
:root[data-theme="dark"] .bubble { background: #26262A; }
.within { padding-right: 6px; font-size: 12.5px; color: var(--muted); }
.files { display: flex; flex-wrap: wrap; justify-content: flex-end; gap: 8px; }
.file { display: inline-flex; align-items: center; gap: 8px; max-width: 280px; height: 36px; padding: 0 12px 0 10px; border: 1px solid var(--line); border-radius: 11px; background: var(--surface); font-size: 13px; }
.file span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.file .icon { width: 16px; height: 16px; color: var(--bad); }
.file button { margin-right: -5px; width: 22px; height: 22px; display: grid; place-items: center; border-radius: 6px; color: var(--muted); }
.file button .icon { width: 14px; height: 14px; color: inherit; }
.file button:hover { background: var(--hover); color: var(--ink); }
.reply { margin-top: 24px; }
.reply.fresh { animation: rise .3s ease-out; }
.aside { margin-bottom: 12px; font-size: 14px; color: var(--muted); }
.answer { font-size: 16px; line-height: 1.7; overflow-wrap: anywhere; }
.answer > * + * { margin-top: 14px; }
.answer h3 { margin-top: 30px; font-size: 18px; font-weight: 600; line-height: 1.35; letter-spacing: -.012em; }
.answer h3 + * { margin-top: 10px; }
.answer ul { display: grid; gap: 9px; }
.answer li { position: relative; padding-left: 20px; }
.answer li::before { content: ""; position: absolute; left: 4px; top: .74em; width: 5px; height: 5px; border-radius: 50%; background: color-mix(in srgb, var(--muted) 70%, transparent); }
.answer strong { font-weight: 600; }
.answer code { font: inherit; padding: 1px 5px; border-radius: 5px; background: var(--hover); }
.answer blockquote { margin: 0; padding-left: 14px; border-left: 2px solid var(--line); color: var(--muted); }
.answer figure { margin-block: 18px; }
.answer figure button { display: block; width: 100%; padding: 18px; border: 1px solid var(--line); border-radius: 16px; background: #FFF; cursor: zoom-in; }
.answer figure button:hover { border-color: color-mix(in srgb, var(--muted) 55%, var(--line)); }
.answer figure img { display: block; max-width: 100%; max-height: 460px; margin: 0 auto; }
.answer figcaption { margin-top: 8px; font-size: 13px; line-height: 1.45; color: var(--muted); }
.answer figcaption b { font-weight: 500; color: var(--ink); }
.cite { display: inline-block; min-width: 18px; height: 18px; margin: 0 1px 0 4px; padding: 0 5px; border-radius: 6px; background: var(--press); color: var(--muted); font-size: 11.5px; line-height: 18px; text-align: center; vertical-align: 1.5px; }
.keep { white-space: nowrap; }
.cite:hover { background: var(--accent); color: var(--surface); }
.waiting { color: var(--muted); animation: breathe 1.5s ease-in-out infinite; }
.trouble { color: var(--bad); }
.learning { display: grid; gap: 10px; max-width: 460px; }
.learning p { display: flex; justify-content: space-between; gap: 16px; font-size: 15px; }
.learning p span:last-child { color: var(--muted); }
.learning small { font-size: 13px; color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.actions-row { display: flex; flex-wrap: wrap; align-items: center; gap: 2px; margin: 16px 0 0 -8px; }
.actions-row .ghost { display: inline-flex; align-items: center; gap: 6px; height: 32px; font-size: 13px; font-weight: 400; }
.actions-row .icon { width: 16px; height: 16px; }
.doubts { max-width: 72ch; }
.doubts summary { margin-left: 6px; padding: 3px 12px; border: 1px solid color-mix(in srgb, var(--warn) 35%, var(--line)); border-radius: 99px; color: var(--warn); font-size: 13px; }
.doubts[open] { flex-basis: 100%; order: 1; padding: 8px 0 0 8px; }
.doubts[open] summary { display: inline-block; margin-left: 0; }
.doubts li { margin-top: 10px; }
.doubts li span { color: var(--muted); }
.next { margin-top: 18px; border-top: 1px solid var(--line); }
.next button { display: flex; align-items: center; justify-content: space-between; gap: 16px; width: 100%; padding: 11px 4px; border-bottom: 1px solid var(--line); font-size: 15px; }
.next .icon { width: 16px; height: 16px; color: var(--muted); }
.next button:hover { color: var(--accent); }
.next button:hover .icon { color: inherit; }
.turn:not(:last-child) .next { display: none; }
.dock { position: sticky; bottom: 0; z-index: 1; padding: 18px 0 14px; background: linear-gradient(transparent, var(--canvas) 20px); }
.dock .column { position: relative; }
#down { position: absolute; left: 50%; top: -34px; width: 34px; height: 34px; margin-left: -17px; display: grid; place-items: center; border: 1px solid var(--line); border-radius: 50%; background: var(--surface); box-shadow: var(--lift); }
.composer { border: 1px solid var(--line); border-radius: 24px; background: var(--surface); box-shadow: var(--lift); transition: border-color .15s; }
.composer .files { justify-content: flex-start; padding: 12px 12px 0; }
.composer .file { background: var(--canvas); }
.composer textarea { display: block; width: 100%; max-height: 220px; padding: 15px 20px 6px; border: 0; outline: 0; resize: none; background: none; font-size: 16px; line-height: 1.5; }
.composer .tools { display: flex; align-items: center; gap: 2px; padding: 4px 10px 10px; }
.composer .tool { width: 34px; height: 34px; border-radius: 50%; }
.chip { min-width: 0; display: inline-flex; align-items: center; gap: 6px; height: 34px; padding: 0 12px; border-radius: 99px; color: var(--muted); font-size: 13.5px; }
.chip span { max-width: 300px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.chip .icon { width: 16px; height: 16px; }
.chip .icon:last-child { width: 13px; height: 13px; }
.chip:hover, .chip[aria-expanded="true"] { background: var(--press); color: var(--ink); }
.chip.set { color: var(--accent); }
#send { flex: none; width: 34px; height: 34px; display: grid; place-items: center; border-radius: 50%; background: var(--ink); color: var(--canvas); }
#send:hover:not(:disabled) { background: color-mix(in srgb, var(--ink) 84%, var(--canvas)); }
.noting #send { width: auto; padding: 0 16px; border-radius: 99px; }
.fine { margin-top: 9px; text-align: center; font-size: 12px; color: var(--muted); }
#view-ask.empty .fine { display: none; }
.dropping::after { content: "Drop PDFs to read them here"; position: fixed; inset: 12px; z-index: 6; display: grid; place-items: center; border: 1.5px dashed var(--accent); border-radius: 20px; background: color-mix(in srgb, var(--canvas) 88%, transparent); font-size: 20px; font-weight: 500; }

/* ---- small floating lists */
.pop { position: fixed; inset: auto; margin: 0; padding: 6px; border: 0; border-radius: 14px; background: var(--surface); color: var(--ink); box-shadow: var(--float); }
.pop:popover-open { animation: rise .14s ease-out; }
.pop button { display: flex; align-items: center; gap: 10px; width: 100%; min-height: 34px; padding: 6px 10px; border-radius: 9px; }
.pop button:hover, .pop button:focus-visible { background: var(--hover); outline: 0; }
.pop button .icon { width: 16px; height: 16px; color: var(--muted); }
.pop .bad, .pop .bad .icon { color: var(--bad); }
#row-menu { width: 160px; }
#scope-pop { width: min(420px, calc(100vw - 24px)); }
#scope-pop input { width: 100%; height: 36px; padding: 0 10px; border: 0; border-bottom: 1px solid var(--line); outline: 0; background: none; }
#scope-list { max-height: 300px; margin-top: 6px; overflow-y: auto; }
#scope-list h3 { padding: 10px 10px 4px; font-size: 12px; color: var(--muted); }
#scope-list button span { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
#scope-list button small { font-size: 12.5px; color: var(--muted); }
#scope-list [aria-selected="true"] { background: var(--hover); font-weight: 500; }

/* ---- sources */
.sources { grid-column: 3; min-width: 0; overflow: hidden; background: var(--surface); }
.sources-in { width: 400px; height: 100dvh; display: flex; flex-direction: column; border-left: 1px solid var(--line); }
.sources header { flex: none; display: flex; align-items: center; justify-content: space-between; height: 52px; padding: 0 12px 0 20px; border-bottom: 1px solid var(--line); }
.sources header h2 { font-size: 15px; font-weight: 600; }
.sources ol { flex: 1; min-height: 0; overflow-y: auto; padding: 0 20px 40px; }
.sources li { padding: 16px 0; border-bottom: 1px solid var(--line); scroll-margin: 8px; }
.sources .top { display: flex; gap: 10px; align-items: flex-start; }
.index { flex: none; min-width: 20px; height: 20px; padding: 0 5px; border-radius: 6px; background: var(--press); font-size: 12px; line-height: 20px; text-align: center; color: var(--muted); }
.where { font-weight: 500; line-height: 1.4; }
.where:hover { color: var(--accent); }
.page { display: block; margin-top: 2px; font-size: 13px; color: var(--muted); }
.passage { margin-top: 10px; line-height: 1.6; color: var(--muted); overflow-wrap: anywhere; }
.thumb { display: block; width: 100%; margin-top: 12px; padding: 10px; border: 1px solid var(--line); border-radius: 12px; background: #FFF; cursor: zoom-in; }
.thumb:hover { border-color: color-mix(in srgb, var(--muted) 55%, var(--line)); }
.thumb img { display: block; max-width: 100%; max-height: 220px; margin: 0 auto; }
.gone { display: block; padding: 22px 12px; text-align: center; font-size: 13px; color: #71717A; }
.sources .more { margin-top: 6px; font-size: 13px; color: var(--muted); text-decoration: underline; text-decoration-color: var(--line); text-underline-offset: 3px; }
.sources .more:hover { color: var(--ink); }
mark { background: var(--mark); color: var(--ink); border-radius: 2px; box-shadow: 0 0 0 1.5px var(--mark); }
.flash { animation: flash 1.6s ease-out; }

/* ---- research */
.head { margin-top: 28px; }
.bar { display: flex; align-items: center; gap: 6px; margin-top: 28px; padding: 8px 8px 8px 20px; border: 1px solid var(--line); border-radius: 18px; background: var(--surface); box-shadow: var(--lift); }
.bar input { flex: 1; min-width: 0; height: 36px; border: 0; outline: 0; background: none; font-size: 16px; }
.report { margin-top: 44px; transition: opacity .15s; }
.report[aria-busy="true"] { opacity: .45; }
.report h2 { margin-top: 40px; font-size: 20px; font-weight: 600; letter-spacing: -.012em; }
.report .summary { color: var(--muted); }
.report .summary strong { font-weight: 500; color: var(--ink); }
.points { display: grid; gap: 14px; margin-top: 16px; font-size: 16px; line-height: 1.65; }
.points li { position: relative; padding-left: 20px; max-width: 76ch; overflow-wrap: anywhere; }
.points strong { font-weight: 600; }
.points li::before { content: ""; position: absolute; left: 4px; top: .72em; width: 5px; height: 5px; border-radius: 50%; background: color-mix(in srgb, var(--muted) 70%, transparent); }
.refs { margin-top: 14px; border-top: 1px solid var(--line); }
.refs li { display: flex; gap: 12px; padding: 12px 0; border-bottom: 1px solid var(--line); scroll-margin: 90px; }
.refs .page { display: inline; }
.refs .kind { color: var(--muted); }
.none { margin-top: 14px; color: var(--muted); }
.deep-card { margin-top: 14px; padding: 16px 18px; border: 1px solid var(--line); border-radius: 14px; background: var(--surface); }
.deep-card h3 { font-size: 15px; font-weight: 600; margin-bottom: 8px; }
.deep-meta { font-size: 13px; color: var(--muted); margin-bottom: 8px; }
.deep-card p { margin-top: 6px; line-height: 1.6; }

/* ---- library */
.panel { margin-top: 28px; padding: 22px; border: 1px solid var(--line); border-radius: 20px; background: var(--surface); }
.drop { position: relative; display: grid; place-items: center; gap: 4px; margin-top: 16px; padding: 32px 20px; border: 1px dashed color-mix(in srgb, var(--muted) 45%, var(--line)); border-radius: 14px; text-align: center; cursor: pointer; }
.drop:hover, .drop.over { background: var(--hover); border-color: var(--muted); }
.drop:focus-within { outline: 2px solid var(--accent); outline-offset: 2px; }
.drop u { text-underline-offset: 3px; text-decoration-color: var(--muted); }
.drop small { font-size: 13px; color: var(--muted); }
.chosen { display: grid; margin-top: 12px; }
.chosen li { display: flex; gap: 12px; align-items: center; padding: 6px 0; border-bottom: 1px solid var(--line); }
.chosen li span:first-child { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.chosen .size { font-size: 13px; color: var(--muted); }
.fields { display: flex; flex-wrap: wrap; align-items: flex-end; gap: 14px 20px; margin-top: 18px; }
.fields label { display: grid; gap: 5px; font-size: 13px; color: var(--muted); }
.fields .input { color: var(--ink); font-size: 14px; }
.fields .grow { flex: 1 1 260px; }
.fields output { min-width: 2ch; color: var(--ink); }
.slider { display: flex; align-items: center; gap: 10px; height: 34px; }
.slider input { width: 180px; margin: 0; accent-color: var(--accent); }
.hint { margin-top: 14px; font-size: 13px; color: var(--warn); }
.toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin: 36px 0 8px; }
.toolbar .input { flex: 0 1 280px; }
.toolbar .group { display: flex; gap: 8px; margin-left: auto; }
.toolbar button span { margin-left: 6px; font-size: 13px; color: var(--muted); }
table { width: 100%; border-collapse: collapse; }
th { padding: 10px 12px; font-weight: 400; font-size: 13px; color: var(--muted); text-align: left; border-bottom: 1px solid var(--line); white-space: nowrap; }
td { padding: 8px 12px; border-bottom: 1px solid var(--line); }
th:first-child, td:first-child { padding-left: 4px; }
th:last-child, td:last-child { padding-right: 4px; }
.right { text-align: right; }
.docs tbody tr:hover { background: var(--hover); }
.docs tbody tr:hover .ghost, .docs tbody tr:hover .guess { color: var(--ink); }
.docs .title { overflow-wrap: anywhere; }
.docs .title button:hover { color: var(--accent); }
.docs .label { white-space: nowrap; width: 230px; }
.docs .actions { white-space: nowrap; text-align: right; width: 1%; }
.docs .actions button { height: 28px; padding: 0 8px; font-weight: 400; }
.docs .actions .ghost:hover { background: var(--press); }
.docs .actions .forget:hover { color: var(--bad); }
.domain { width: 178px; height: 28px; margin-left: -8px; padding: 0 8px; border: 1px solid transparent; border-radius: 8px; background: none; text-overflow: ellipsis; }
.domain:hover { border-color: var(--line); background: var(--surface); }
.domain:focus { border-color: var(--muted); background: var(--surface); outline: 0; }
.guess { font-size: 12px; color: var(--muted); }

/* ---- evaluation */
.cells { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 1px; margin-top: 32px; border: 1px solid var(--line); border-radius: 20px; background: var(--line); overflow: hidden; }
.cell { display: flex; flex-direction: column; padding: 18px 20px 20px; background: var(--surface); }
.cell.all { grid-column: 1 / -1; }
.cell h3 { font-size: 13px; color: var(--muted); }
.cell .value { margin-top: 8px; font-size: 32px; font-weight: 500; line-height: 1.15; letter-spacing: -.03em; }
.cell .note { margin: 6px 0 16px; font-size: 13px; color: var(--muted); }
.cell .foot-line { margin-top: auto; }
.meter { height: 4px; border-radius: 4px; background: color-mix(in srgb, var(--accent) 18%, var(--surface)); overflow: hidden; }
.meter i, .bars i { display: block; height: 100%; background: var(--accent); }
.meter i { width: 0; transition: width .3s; }
.meter.unknown i { width: 30%; animation: sweep 1.4s ease-in-out infinite; }
.ladder { display: grid; grid-auto-flow: column; grid-auto-columns: 1fr; gap: 3px; }
.ladder li { height: 4px; border-radius: 4px; background: color-mix(in srgb, var(--accent) 18%, var(--surface)); }
.ladder .reached { background: var(--accent); }
.specs { display: flex; flex-wrap: wrap; gap: 14px 44px; margin-top: 10px; }
.specs dt { font-size: 13px; color: var(--muted); }
.specs dd { font-size: 17px; font-weight: 500; letter-spacing: -.01em; }
.part { margin-top: 48px; }
.part h2 { font-size: 20px; font-weight: 600; letter-spacing: -.012em; }
.bars { margin-top: 14px; display: grid; gap: 10px; }
.bars li { display: grid; grid-template-columns: minmax(120px, 200px) minmax(0, 1fr) 44px; align-items: center; gap: 16px; }
.bars li > span:first-child { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.bars div { height: 10px; }
.bars i { border-radius: 0 4px 4px 0; min-width: 2px; }
.scroller { overflow-x: auto; margin-top: 6px; }
.history td { font-size: 13px; white-space: nowrap; }

/* ---- background jobs */
.tray { flex: none; max-height: min(48vh, 440px); overflow-y: auto; padding: 0 32px; border-top: 1px solid var(--line); background: var(--surface); }
.job { max-width: 1100px; margin: 0 auto; }
.job + .job { border-top: 1px solid var(--line); }
.job header { display: flex; align-items: center; gap: 10px; min-height: 48px; }
.job header b { font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.job header .time { font-size: 13px; color: var(--muted); }
.job .state { color: var(--muted); white-space: nowrap; }
.dot { flex: none; width: 8px; height: 8px; border-radius: 50%; background: var(--muted); }
.job[data-status="running"] .dot { background: var(--accent); animation: breathe 1.4s ease-in-out infinite; }
.job[data-status="done"] .dot { background: var(--accent); }
.job[data-status="error"] .dot { background: var(--bad); }
.job[data-status="error"] .state { color: var(--bad); }
.job .body { display: grid; grid-template-columns: minmax(0, 1fr); gap: 20px; padding-bottom: 20px; }
.job .body:has(.outcome:not(:empty)) { grid-template-columns: minmax(0, 1fr) 320px; }
.log { max-height: 190px; overflow-y: auto; padding: 10px 14px; border: 1px solid var(--line); border-radius: 12px; background: var(--canvas); font-size: 13px; line-height: 1.65; color: var(--muted); overflow-wrap: anywhere; }
.log .miss { color: var(--warn); }
.outcome dl { display: grid; grid-template-columns: auto 1fr; gap: 3px 12px; }
.outcome dt { font-weight: 500; text-align: right; }
.outcome h3 { margin-top: 14px; font-weight: 500; }
.outcome li { margin-top: 5px; font-size: 13px; color: var(--muted); }

/* ---- layers */
dialog { padding: 0; border: 1px solid var(--line); background: var(--surface); color: var(--ink); }
dialog::backdrop { background: rgb(9 9 11 / .36); }
.sheet { width: min(620px, 100vw); max-width: none; height: 100dvh; max-height: none; margin: 0 0 0 auto; border-width: 0 0 0 1px; }
.sheet[open] { animation: slide .22s ease-out; }
.sheet .inner { min-height: 100%; padding: 24px 28px 48px; }
.titled { display: flex; gap: 16px; align-items: flex-start; justify-content: space-between; }
.titled h2 { font-size: 22px; font-weight: 600; line-height: 1.3; letter-spacing: -.015em; overflow-wrap: anywhere; }
.titled .tool { margin: -2px -8px 0 0; }
.facts { margin-top: 8px; font-size: 13px; color: var(--muted); overflow-wrap: anywhere; }
.acts { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 18px; }
.aspects { margin-top: 24px; border-top: 1px solid var(--line); }
.aspects div { display: grid; grid-template-columns: 76px minmax(0, 1fr) auto; gap: 16px; padding: 14px 0; border-bottom: 1px solid var(--line); }
.aspects dt { color: var(--muted); }
.aspects dd { line-height: 1.6; overflow-wrap: anywhere; }
.aspects span { font-size: 13px; color: var(--muted); }
.sheet h3 { margin-top: 32px; font-size: 17px; font-weight: 600; letter-spacing: -.01em; }
.gallery { display: grid; grid-template-columns: 1fr 1fr; gap: 22px 16px; margin-top: 14px; }
.plate { display: block; min-width: 0; }
.plate img { display: block; width: 100%; height: 150px; object-fit: contain; padding: 10px; background: #FFF; border: 1px solid var(--line); border-radius: 12px; }
.plate:hover img { border-color: var(--muted); }
.plate b { display: flex; justify-content: space-between; margin-top: 7px; font-weight: 500; font-size: 13px; }
.plate b span:last-child { font-weight: 400; color: var(--muted); }
.plate small { display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 2; overflow: hidden; margin-top: 2px; font-size: 13px; line-height: 1.45; color: var(--muted); }
.viewer { width: min(960px, calc(100vw - 32px)); max-width: none; max-height: calc(100dvh - 32px); border-radius: 20px; }
.viewer .inner { padding: 22px 26px 28px; }
.viewer img { display: block; max-width: 100%; max-height: 60vh; margin: 16px auto 0; padding: 14px; background: #FFF; border: 1px solid var(--line); border-radius: 14px; }
.viewer .titled h2 { font-size: 17px; }
.viewer .caption { margin-top: 18px; max-width: 78ch; font-size: 15px; line-height: 1.6; }
.viewer h3 { margin-top: 18px; font-weight: 600; }
.viewer .told { max-width: 78ch; margin-top: 6px; line-height: 1.6; }
.viewer details { margin-top: 18px; color: var(--muted); }
.viewer details p { margin-top: 6px; max-width: 78ch; }
.viewer summary:hover { color: var(--ink); }
.ask-first { width: min(420px, calc(100vw - 32px)); border-radius: 20px; }
.ask-first .inner { padding: 22px 24px; }
.ask-first h2 { font-size: 17px; font-weight: 600; }
.ask-first p { margin-top: 8px; color: var(--muted); overflow-wrap: anywhere; }
.ask-first form { display: flex; justify-content: flex-end; gap: 8px; margin-top: 20px; }
.toast { position: fixed; top: 16px; left: 50%; transform: translateX(-50%); z-index: 7; max-width: min(460px, calc(100vw - 48px)); padding: 10px 16px; border-radius: 12px; background: var(--ink); color: var(--canvas); }
.scrim { display: none; }

@keyframes breathe { 50% { opacity: .4; } }
@keyframes flash { from { background: var(--mark); } }
@keyframes rise { from { opacity: 0; transform: translateY(6px); } }
@keyframes slide { from { transform: translateX(28px); opacity: 0; } }
@keyframes sweep { from { transform: translateX(-100%); } to { transform: translateX(340%); } }
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation: none !important; transition: none !important; scroll-behavior: auto !important; } }

@media (max-width: 1240px) {        /* the sources lie over the answer instead of narrowing it */
  body.sources-open, .side-closed body.sources-open { grid-template-columns: 264px minmax(0, 1fr) 0; }
  .side-closed body.sources-open { grid-template-columns: 0 minmax(0, 1fr) 0; }
  .sources { position: fixed; inset: 0 0 0 auto; z-index: 4; width: min(400px, 100vw); visibility: hidden; transform: translateX(100%); transition: transform var(--glide), visibility .26s; }
  .sources-in { width: 100%; }
  .sources-open .sources { visibility: visible; transform: none; box-shadow: var(--float); }
}
@media (max-width: 900px) {        /* the sidebar slides over the page */
  body, .side-closed body, body.sources-open, .side-closed body.sources-open { grid-template-columns: 0 minmax(0, 1fr) 0; }
  .side { position: fixed; inset: 0 auto 0 0; z-index: 4; width: 284px; visibility: hidden; transform: translateX(-100%); transition: transform var(--glide), visibility .26s; }
  .side-in, .side-closed .side-in { width: 284px; transform: none; visibility: inherit; }
  .menu-open .side { visibility: visible; transform: none; }
  .menu-open .scrim { display: block; position: fixed; inset: 0; z-index: 3; background: rgb(9 9 11 / .36); }
  .topbar .when-closed { display: inline-grid; }
  .view { padding: 16px 18px 48px; scrollbar-gutter: auto; }
  .tray { padding: 0 18px; }
  .job .body:has(.outcome:not(:empty)) { grid-template-columns: minmax(0, 1fr); }
  .cells { grid-template-columns: 1fr 1fr; }
}
@media (max-width: 640px) {
  h1 { font-size: 25px; }
  .turn:last-child { min-height: calc(100dvh - 180px); }
  .chip span { max-width: 130px; }
  .answer figure button { padding: 10px; }
  .bar { flex-wrap: wrap; padding: 8px; }
  .bar input { flex-basis: 100%; padding: 0 8px; }
  .bar .primary { margin-left: auto; }
  .docs thead { display: none; }
  .docs tr { display: grid; grid-template-columns: minmax(0, 1fr) auto auto; align-items: center; padding: 10px 0; border-bottom: 1px solid var(--line); }
  .docs td { padding: 2px 4px; border: 0; }
  .docs .title { grid-column: 1 / -1; }
  .docs .label { width: auto; display: flex; align-items: center; }
  .docs .actions { width: auto; }
  .domain { width: 100%; margin-left: -4px; padding: 0 3px; }
  .toolbar .input { flex: 1 1 100%; }
  .aspects div { grid-template-columns: minmax(0, 1fr) auto; gap: 4px 16px; }
  .aspects dd { grid-column: 1 / -1; grid-row: 2; }
  .bars li { grid-template-columns: minmax(0, 1fr) 40px; gap: 4px 12px; }
  .bars li > span:first-child { grid-column: 1 / -1; }
}
</style>
</head>
<body>
<svg hidden>
  <symbol id="i-side" viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="16" rx="3.5"/><path d="M9.5 4v16"/></symbol>
  <symbol id="i-new" viewBox="0 0 24 24"><path d="M12 4H7a3 3 0 0 0-3 3v10a3 3 0 0 0 3 3h10a3 3 0 0 0 3-3v-5"/><path d="m18.2 3.4 2.4 2.4-8.4 8.4-3.2.8.8-3.2z"/></symbol>
  <symbol id="i-ask" viewBox="0 0 24 24"><path d="M20.5 11.6a8 8 0 0 1-11.7 7.1L4 20l1.3-4.4a8 8 0 1 1 15.2-4z"/></symbol>
  <symbol id="i-research" viewBox="0 0 24 24"><path d="m12 3.5 8.5 4.6-8.5 4.6-8.5-4.6z"/><path d="m3.5 12.4 8.5 4.6 8.5-4.6"/><path d="m3.5 16.4 8.5 4.6 8.5-4.6" opacity=".55"/></symbol>
  <symbol id="i-library" viewBox="0 0 24 24"><path d="M4.5 4.5v15M9 4.5v15M13.4 5.4l4.6 14.2"/></symbol>
  <symbol id="i-evaluation" viewBox="0 0 24 24"><path d="M5 20v-7M12 20V4M19 20v-11"/></symbol>
  <symbol id="i-more" viewBox="0 0 24 24"><path d="M5.5 12h.01M12 12h.01M18.5 12h.01" stroke-width="2.8"/></symbol>
  <symbol id="i-chevron" viewBox="0 0 24 24"><path d="m9 5.5 6.5 6.5L9 18.5"/></symbol>
  <symbol id="i-expand" viewBox="0 0 24 24"><path d="m6 9.5 6 6 6-6"/></symbol>
  <symbol id="i-plus" viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></symbol>
  <symbol id="i-up" viewBox="0 0 24 24"><path d="M12 19V5.5M6 11l6-6 6 6" stroke-width="2.1"/></symbol>
  <symbol id="i-down" viewBox="0 0 24 24"><path d="M12 5v13.5M6 13l6 6 6-6"/></symbol>
  <symbol id="i-close" viewBox="0 0 24 24"><path d="m6 6 12 12M18 6 6 18"/></symbol>
  <symbol id="i-scope" viewBox="0 0 24 24"><path d="M5 4.5h9.5a3 3 0 0 1 3 3v12H8a3 3 0 0 1-3-3z"/><path d="M8.5 9h5.5M8.5 12.5h5.5"/></symbol>
  <symbol id="i-pen" viewBox="0 0 24 24"><path d="m15.6 5.2 3.2 3.2L8.4 18.8l-4.2 1 1-4.2zM13.2 7.6l3.2 3.2"/></symbol>
  <symbol id="i-file" viewBox="0 0 24 24"><path d="M13.5 3.5H7.5a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2h9a2 2 0 0 0 2-2v-10z"/><path d="M13.5 3.5v5h5"/></symbol>
  <symbol id="i-copy" viewBox="0 0 24 24"><rect x="8.5" y="8.5" width="11.5" height="11.5" rx="2.6"/><path d="M15.5 5.5A2 2 0 0 0 13.5 4H6.6A2.6 2.6 0 0 0 4 6.6v6.9a2 2 0 0 0 1.5 2"/></symbol>
  <symbol id="i-check" viewBox="0 0 24 24"><path d="m5 12.5 4.6 4.6L19.5 7.2"/></symbol>
  <symbol id="i-source" viewBox="0 0 24 24"><path d="M12 6.6C10.2 5.2 7.6 4.6 4 4.6v13.2c3.6 0 6.2.6 8 2 1.8-1.4 4.4-2 8-2V4.6c-3.6 0-6.2.6-8 2zM12 6.6v13.2"/></symbol>
  <symbol id="i-bin" viewBox="0 0 24 24"><path d="M4.5 6.5h15M9.5 6.5v-2h5v2M6.5 6.5l.9 13h9.2l.9-13M10.2 10.5v5.5M13.8 10.5v5.5"/></symbol>
  <symbol id="i-dark" viewBox="0 0 24 24"><path d="M20 14.2A8.3 8.3 0 0 1 9.8 4a8.3 8.3 0 1 0 10.2 10.2z"/></symbol>
  <symbol id="i-light" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 3v1.8M12 19.2V21M3 12h1.8M19.2 12H21M5.6 5.6l1.3 1.3M17.1 17.1l1.3 1.3M18.4 5.6l-1.3 1.3M6.9 17.1l-1.3 1.3"/></symbol>
</svg>

<aside class="side" id="side" aria-label="Sidebar"><div class="side-in">
  <div class="brand">
    <div><strong>{{name}}</strong><span>Built by {{creator}}</span></div>
    <button type="button" class="tool" data-side aria-controls="side"><svg class="icon"><use href="#i-side"/></svg></button>
  </div>
  <div class="menu"><button type="button" data-new><svg class="icon"><use href="#i-new"/></svg>New chat</button></div>
  <nav class="menu" aria-label="Views">
    <a href="#ask" data-view="ask"><svg class="icon"><use href="#i-ask"/></svg>Ask</a>
    <a href="#research" data-view="research"><svg class="icon"><use href="#i-research"/></svg>Research</a>
    <a href="#library" data-view="library"><svg class="icon"><use href="#i-library"/></svg>Upload &amp; Library</a>
    <a href="#evaluation" data-view="evaluation"><svg class="icon"><use href="#i-evaluation"/></svg>Evaluation</a>
  </nav>
  <div class="browse" id="browse">
    <details class="domains" id="domains-box">
      <summary><svg class="icon"><use href="#i-chevron"/></svg>Domains <b id="domain-now"></b></summary>
      <div class="pills" id="domains" role="group" aria-label="Domains"></div>
    </details>
    <div id="chats"></div>
  </div>
  <div class="foot">
    <div><p class="badge" id="badge"><span>Connecting</span></p><button type="button" class="tool" id="theme"></button></div>
    <dl class="vitals" id="vitals"></dl>
  </div>
</div></aside>
<div class="scrim" id="scrim"></div>

<main>
  <div class="topbar">
    <button type="button" class="tool when-closed" data-side aria-controls="side"><svg class="icon"><use href="#i-side"/></svg></button>
    <button type="button" class="tool when-closed" data-new aria-label="New chat" title="New chat"><svg class="icon"><use href="#i-new"/></svg></button>
    <button type="button" id="here" aria-haspopup="menu"><span></span><svg class="icon"><use href="#i-expand"/></svg></button>
  </div>

  <section class="view empty" id="view-ask" aria-label="Ask" hidden>
    <div class="column" id="welcome"></div>
    <div class="column" id="stream" role="log" aria-label="Questions and answers"></div>
    <div class="dock"><div class="column">
      <button type="button" id="down" aria-label="Go to the end" hidden><svg class="icon"><use href="#i-down"/></svg></button>
      <form class="composer" id="composer">
        <div class="files" id="attached" hidden></div>
        <textarea id="question" rows="1"></textarea>
        <div class="tools">
          <button type="button" class="tool" id="attach" aria-label="Add PDFs" title="Add PDFs"><svg class="icon"><use href="#i-plus"/></svg></button>
          <input type="file" class="unseen" id="attach-files" accept=".pdf,application/pdf" multiple tabindex="-1" aria-hidden="true">
          <button type="button" class="chip" id="scope" aria-haspopup="dialog" aria-expanded="false"><svg class="icon"><use href="#i-scope"/></svg><span></span><svg class="icon"><use href="#i-expand"/></svg></button>
          <span class="space"></span>
          <button type="button" class="chip" id="note"></button>
          <button id="send"></button>
        </div>
      </form>
      <p class="fine" id="fine"></p>
      <div id="starters"></div>
    </div></div>
  </section>

  <section class="view" id="view-research" aria-label="Research" hidden>
    <div class="column">
      <div class="segmented" role="radiogroup" aria-label="Kind of research">
        <label><input type="radio" name="mode" value="gaps" checked><span>Patterns &amp; loopholes</span></label>
        <label><input type="radio" name="mode" value="plan"><span>Design plan</span></label>
        <label><input type="radio" name="mode" value="deep"><span>Deep research</span></label>
        <label><input type="radio" name="mode" value="timeline"><span>Live &amp; Timeline</span></label>
      </div>
      <div class="head"><h1 id="research-title"></h1><p class="lede" id="research-lede"></p></div>
      <form class="bar" id="research">
        <input id="target" maxlength="500" autocomplete="off">
        <select class="ghost" id="limit" aria-label="Number of papers to read"></select>
        <button type="button" class="plain" id="sync-live" hidden>Sync live updates</button>
        <button class="primary" id="run"></button>
      </form>
      <div class="report" id="report-gaps" aria-live="polite"></div>
      <div class="report" id="report-plan" aria-live="polite" hidden></div>
      <div class="report" id="report-deep" aria-live="polite" hidden></div>
      <div class="report" id="report-timeline" aria-live="polite" hidden></div>
    </div>
  </section>

  <section class="view" id="view-library" aria-label="Upload and library" hidden>
    <div class="column wide">
      <h1>Library</h1>
      <p class="lede" id="library-lede"></p>
      <div class="panel">
        <div class="segmented" role="radiogroup" aria-label="How to add papers">
          <label><input type="radio" name="intake" value="upload" checked><span>Upload PDFs or books</span></label>
          <label><input type="radio" name="intake" value="fetch"><span>Research a list, topic or URL</span></label>
        </div>
        <form id="upload">
          <label class="drop"><input type="file" class="unseen" accept=".pdf,application/pdf" multiple>
            <span>Drop PDFs here, or <u>choose files</u></span><small>Papers or whole books. Scanned pages are read too.</small></label>
          <ul class="chosen"></ul>
          <div class="fields">
            <label class="grow">Domain<input class="input" name="domain" list="domain-names" maxlength="80" autocomplete="off" placeholder="Leave empty to let Pagelvo recognise it"></label>
            <button class="primary" disabled>Learn PDFs</button>
          </div>
        </form>
        <form id="fetch" hidden>
          <label class="drop"><input type="file" class="unseen" accept=".pdf,application/pdf">
            <span>Drop a reading list PDF here, or <u>choose a file</u></span><small>Pagelvo looks up every title and link on it and downloads the open PDFs.</small></label>
          <ul class="chosen"></ul>
          <div class="fields">
            <label class="grow">Or a topic, paper title or URL<input class="input" name="target" maxlength="500" autocomplete="off"></label>
            <label class="grow">Domain<input class="input" name="domain" list="domain-names" maxlength="80" autocomplete="off" placeholder="Optional"></label>
            <label>New PDFs at most<span class="slider"><input type="range" name="max_pdfs" min="1" max="25" value="5"><output>5</output></span></label>
            <button class="primary">Start research</button>
          </div>
          <p class="hint" id="no-search" hidden>APIFY_API_TOKEN is not set in .env. Research stops at the first paper that arXiv and OpenAlex do not have.</p>
        </form>
      </div>
      <div class="toolbar">
        <input class="input" type="search" id="find" placeholder="Search titles" aria-label="Search titles">
        <select class="plain" id="filter" aria-label="Domain"></select>
        <div class="group"><button type="button" class="plain" id="study"></button><button type="button" class="plain" id="evaluate">Re-evaluate</button></div>
      </div>
      <table class="docs"><thead><tr><th>Title</th><th>Domain</th><th class="right">Pages</th><th><span class="unseen">Actions</span></th></tr></thead><tbody id="docs"></tbody></table>
      <p class="none" id="no-docs" hidden></p>
    </div>
  </section>

  <section class="view" id="view-evaluation" aria-label="Evaluation" hidden><div class="column wide" id="evaluation"></div></section>
  <section class="tray" id="tray" aria-label="Background jobs" hidden></section>
</main>

<aside class="sources" id="sources" aria-label="Sources"><div class="sources-in">
  <header><h2 id="sources-title">Sources</h2><button type="button" class="tool" id="sources-close" aria-label="Close sources"><svg class="icon"><use href="#i-close"/></svg></button></header>
  <ol id="sources-list"></ol>
</div></aside>

<div class="pop" id="scope-pop" popover role="dialog" aria-label="Papers to search">
  <input id="scope-find" placeholder="Find a paper or a domain" aria-label="Find a paper or a domain" autocomplete="off">
  <div id="scope-list" role="listbox" aria-label="Papers to search"></div>
</div>
<div class="pop" id="row-menu" popover role="menu">
  <button type="button" role="menuitem" id="chat-rename"><svg class="icon"><use href="#i-pen"/></svg>Rename</button>
  <button type="button" role="menuitem" id="chat-delete" class="bad"><svg class="icon"><use href="#i-bin"/></svg>Delete</button>
</div>

<datalist id="domain-names"></datalist>
<dialog class="sheet" id="paper" aria-labelledby="paper-title"><div class="inner"></div></dialog>
<dialog class="viewer" id="figure" aria-labelledby="figure-title"><div class="inner"></div></dialog>
<dialog class="ask-first" id="sure" aria-labelledby="sure-title"><div class="inner">
  <h2 id="sure-title"></h2>
  <p id="sure-text"></p>
  <form method="dialog"><button class="plain" value="no" id="sure-no" autofocus></button><button class="primary danger" value="yes" id="sure-yes"></button></form>
</div></dialog>
<div class="toast" id="toast" role="status" hidden></div>

<script nonce="{{nonce}}">
"use strict";
const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
/* talk is the open conversation. An answer that arrives after the person went on to another one still finds its own. */
const S = { status: null, docs: [], chats: [], domain: "", doc: "", many: [], files: [], noting: false, mode: "gaps", talk: { id: "", title: "" } };

/* Titles, passages and notes come out of other people's files, so they only ever enter the page as text, never as HTML. */
function h(tag, props = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value == null || value === false) continue;
    if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else if (key in el && key !== "list") el[key] = value;
    else el.setAttribute(key, value === true ? "" : value);
  }
  el.append(...kids.flat(Infinity).filter(kid => kid != null && kid !== false && kid !== ""));
  return el;
}
function icon(name) {
  const [svg, use] = ["svg", "use"].map(tag => document.createElementNS("http://www.w3.org/2000/svg", tag));
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  use.setAttribute("href", "#i-" + name);
  svg.append(use);
  return svg;
}

const num = n => n == null ? "–" : n.toLocaleString("en-US");
const short = n => n >= 1e6 ? (n / 1e6).toFixed(1) + "M" : n >= 1e3 ? (n / 1e3).toFixed(1) + "K" : String(n);
const pct = x => x == null ? "–" : (x * 100).toFixed(1).replace(/\.0$/, "") + "%";
const count = (n, one, many = one + "s") => `${num(n)} ${n === 1 ? one : many}`;
const when = ts => new Date(ts * 1000).toLocaleString(undefined, { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });
const clock = s => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
const size = b => b >= 1e6 ? (b / 1e6).toFixed(1) + " MB" : Math.max(1, Math.round(b / 1e3)) + " KB";
const flat = text => (text || "").replace(/\s+/g, " ").trim();
const pause = ms => new Promise(done => setTimeout(done, ms));
const keep = (key, value) => { try { localStorage.setItem("pagelvo-" + key, value); } catch { /* private window: the choice lasts until the tab closes */ } };
const still = matchMedia("(prefers-reduced-motion: reduce)"), narrow = matchMedia("(max-width: 900px)");

async function api(path, body) {
  const options = body === undefined ? {} : body instanceof FormData ? { method: "POST", body }
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  let response;
  try { response = await fetch("/api/" + path, options); }
  catch { throw new Error("Pagelvo is not answering. Check that ui.py is still running."); }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw Object.assign(new Error(data.error || `The request failed (${response.status}).`), { status: response.status });
  return data;
}

let hush;
function toast(message) {
  $("#toast").textContent = message;
  $("#toast").hidden = false;
  clearTimeout(hush);
  hush = setTimeout(() => { $("#toast").hidden = true; }, 5000);
}

/* Asks before something is lost, or for a new name when `name` is given. -> true, the name, or false */
function sure({ title, text, no = "Cancel", yes, name }) {
  const dialog = $("#sure"), field = name != null && h("input", { class: "input", value: name, maxLength: 120, "aria-label": title });
  $("#sure-title").textContent = title;
  $("#sure-text").replaceChildren(field || text);
  $("#sure-no").textContent = no;
  $("#sure-yes").textContent = yes;
  $("#sure-yes").classList.toggle("danger", !field);
  dialog.returnValue = "no";
  if (field) field.addEventListener("keydown", event => { if (event.key === "Enter") { event.preventDefault(); $("#sure-yes").click(); } });
  return new Promise(done => {
    dialog.onclose = () => done(dialog.returnValue === "yes" && (field ? field.value.trim() : true));
    dialog.showModal();
    if (field) field.select();
  });
}

/* ---- shared state */
async function refresh() {
  const [status, { docs }] = await Promise.all([api("status"), api("docs")]);
  Object.assign(S, { status, docs });
  if (!status.domains.some(d => d.name === S.domain)) S.domain = "";
  if (!docs.some(d => d.id === S.doc)) S.doc = "";
  S.many = S.many.filter(id => docs.some(d => d.id === id));
  $("#domain-names").replaceChildren(...status.domains.map(d => h("option", { value: d.name })));
  $("#no-search").hidden = status.web_search;
  paintScope(); paintWelcome(); paintLibrary(); paintEvaluation();
}

const titleOf = id => S.docs.find(d => d.id === id)?.title || "";
const scope = () => S.many.length ? { docs: S.many } : S.doc ? { doc: S.doc } : S.domain ? { domain: S.domain } : {};
const scopeName = () => S.many.length ? count(S.many.length, "added paper") : S.doc ? titleOf(S.doc) : S.domain;

function setScope(domain, doc = "", many = []) {
  Object.assign(S, { domain, doc, many });
  if (here() === "research" && S.mode === "gaps") $("#target").value = domain;       // a plan starts from a goal, not from a domain
  if (S.status) { paintScope(); paintLibrary(); }
}

function paintScope() {
  const { growth: g, neural: n, domains } = S.status;
  $("#badge").replaceChildren(h("span", {}, `Stage ${g.stage}, ${g.stage_name}`),
    h("span", {}, n.loaded ? `${short(n.params)} params on ${n.device.split(":")[0].toUpperCase()}` : "No checkpoint loaded"));
  const pill = (name, label, docs) => h("button", { type: "button", class: "pill", "aria-pressed": String(S.domain === name), onclick: () => setScope(name) }, label, h("span", {}, num(docs)));
  $("#domains").replaceChildren(pill("", "All", g.docs), ...domains.map(d => pill(d.name, d.name, d.docs)));
  $("#domain-now").textContent = S.domain || "All";
  $("#vitals").replaceChildren(...[["Docs", num(g.docs)], ["Figures studied", `${num(g.studied)} / ${num(g.figures)}`], ["Domain", pct(g.domain_acc)], ["Retrieval", pct(g.retrieval_acc)]]
    .map(([label, value]) => h("div", {}, h("dt", {}, label), h("dd", {}, value))));
  $("#scope span").textContent = scopeName() || "All papers";
  $("#scope").classList.toggle("set", !!scopeName());
  $("#scope").title = scopeName() ? `Only ${scopeName()} is searched` : "Choose which papers to search";
  $("#filter").replaceChildren(h("option", { value: "" }, "All domains"), ...domains.map(d => h("option", { value: d.name }, d.name)));
  $("#filter").value = S.domain;
}

/* ---- the list of papers and domains above the question field */
function paintScopes() {
  const words = $("#scope-find").value.toLowerCase().split(/\s+/).filter(Boolean), fits = name => words.every(word => name.toLowerCase().includes(word));
  const option = (label, note, on, pick) => h("button", { type: "button", role: "option", "aria-selected": String(on), onclick: () => { pick(); $("#scope-pop").hidePopover(); box.focus(); } }, h("span", {}, label), note && h("small", {}, note));
  const domains = S.status.domains.filter(d => fits(d.name)), papers = S.docs.filter(d => fits(d.title)).sort((a, b) => a.title.localeCompare(b.title));
  $("#scope-list").replaceChildren(...[
    !words.length && option("All papers", num(S.docs.length), !scopeName(), () => setScope("")),
    domains.length && [h("h3", {}, "Domains"), ...domains.map(d => option(d.name, num(d.docs), !S.doc && S.domain === d.name, () => setScope(d.name)))],
    papers.length && [h("h3", {}, "Papers"), ...papers.map(d => option(d.title, "", S.doc === d.id, () => setScope(S.domain, d.id)))],
    !domains.length && !papers.length && h("p", { class: "quiet" }, "No paper or domain with these words."),
  ].flat().filter(Boolean));
}
/* Lets the arrow keys walk through the buttons of a floating list. */
function walk(event, pop) {
  const step = { ArrowDown: 1, ArrowUp: -1 }[event.key], stops = $$("input, button", pop);
  if (!step) return;
  event.preventDefault();
  stops[(stops.indexOf(document.activeElement) + step + stops.length) % stops.length].focus();
}
$("#scope").popoverTargetElement = $("#scope-pop");
$("#scope-pop").addEventListener("beforetoggle", event => {
  if (event.newState !== "open") return;
  const at = $("#scope").getBoundingClientRect(), pop = $("#scope-pop");
  $("#scope-find").value = "";
  paintScopes();
  pop.style.left = Math.max(12, Math.min(at.left, innerWidth - 432)) + "px";
  pop.style.bottom = innerHeight - at.top + 8 + "px";
});
$("#scope-pop").addEventListener("toggle", event => {
  $("#scope").setAttribute("aria-expanded", event.newState === "open");
  if (event.newState === "open") $("#scope-find").focus();
});
$("#scope-pop").addEventListener("keydown", event => {
  walk(event, $("#scope-pop"));
  if (event.key === "Enter" && event.target.id === "scope-find") { event.preventDefault(); $("#scope-list button")?.click(); }
});
$("#scope-find").addEventListener("input", paintScopes);

/* ---- saved chats */
async function refreshChats() {
  S.chats = (await api("chats")).chats;
  paintChats();
}

function paintChats() {
  const day = 864e5, today = new Date().setHours(0, 0, 0, 0);
  const group = ({ used }) => [["Today", 0], ["Yesterday", 1], ["Previous 7 days", 7], ["Previous 30 days", 30]].find(([, days]) => used * 1000 >= today - days * day)?.[0] || "Older";
  const rows = [];
  let last;
  for (const chat of S.chats) {
    if (group(chat) !== last) rows.push(h("h2", {}, last = group(chat)));
    const more = h("button", { type: "button", class: "tool", "aria-label": `Options for ${chat.title}`, "aria-haspopup": "menu", onclick: () => chatMenu(chat, more) }, icon("more"));
    rows.push(h("div", { class: "chat" + (chat.id === S.talk.id && here() === "ask" ? " on" : "") }, h("a", { href: "#chat/" + chat.id, title: chat.title, "aria-current": chat.id === S.talk.id && here() === "ask" && "page" }, chat.title), more));
  }
  $("#chats").replaceChildren(...rows.length ? rows : [h("h2", {}, "Chats"), h("p", { class: "quiet" }, "Your questions are kept here.")]);
}

function chatMenu(chat, anchor) {
  const menu = $("#row-menu"), at = anchor.getBoundingClientRect(), below = at.bottom + 90 < innerHeight;
  menu.style.left = Math.max(8, Math.min(at.left, innerWidth - 172)) + "px";
  menu.style.top = below ? at.bottom + 4 + "px" : "auto";
  menu.style.bottom = below ? "auto" : innerHeight - at.top + 4 + "px";
  $("#chat-rename").onclick = async () => {
    menu.hidePopover();
    const title = await sure({ title: "Rename this chat", name: chat.title, yes: "Rename" });
    if (title && title !== chat.title) change("rename", { id: chat.id, title });
  };
  $("#chat-delete").onclick = async () => {
    menu.hidePopover();
    if (!await sure({ title: "Delete this chat?", text: `“${chat.title}” and its answers are deleted for good. Your papers and notes stay.`, no: "Keep it", yes: "Delete chat" })) return;
    await change("delete", { id: chat.id });
    if (S.talk.id === chat.id) newChat();
  };
  const change = async (what, body) => {
    try { await api(what, body); } catch (error) { toast(error.message); }
    await refreshChats();
    if (what === "rename" && S.talk.id === body.id) { S.talk.title = body.title; paintPlace(); }
  };
  menu.showPopover();
  $("button", menu).focus();
}
$("#row-menu").addEventListener("keydown", event => walk(event, $("#row-menu")));

function newChat() {
  S.talk = { id: "", title: "" };
  S.files = [];
  $("#stream").replaceChildren();
  $("#view-ask").classList.add("empty");
  closeSources();
  setScope(S.domain);
  setNoting(false);
  if (location.hash !== "#ask") history.pushState(null, "", "#ask");
  route();
}

async function openChat(id) {
  const talk = S.talk = { id, title: S.chats.find(chat => chat.id === id)?.title || "" };
  closeSources();
  S.files = [];
  $("#stream").replaceChildren();
  $("#view-ask").classList.remove("empty");
  paintPlace();
  try {
    const [chat] = await Promise.all([api("chat?id=" + encodeURIComponent(id)), ready]);
    if (S.talk !== talk) return;        // another chat was opened meanwhile
    talk.title = chat.title;
    for (const { question, scope, files, reply } of chat.turns) paintReply(addTurn(question, scope.label, files), reply);
    const last = chat.turns.at(-1)?.scope || {};
    setScope(S.status.domains.some(d => d.name === last.domain) ? last.domain : "", titleOf(last.doc) && last.doc, (last.docs || []).filter(titleOf));
    paintPlace();
    $("#stream").lastElementChild?.scrollIntoView();
  } catch (error) {
    if (S.talk !== talk) return;
    toast(error.message);
    newChat();
  }
}

/* ---- figures */
const figureName = f => f.name || "Picture";
/* A saved chat may show a picture whose paper was forgotten since. */
const image = (f, alt) => h("img", { src: f.src, alt: f.caption || alt || figureName(f), loading: "lazy", decoding: "async", onerror: event => event.target.replaceWith(h("span", { class: "gone" }, "This picture is not in the library any more.")) });
function plate(f) {
  return h("button", { type: "button", class: "plate", title: f.title, onclick: () => showFigure(f) },
    image(f),
    h("b", {}, h("span", {}, figureName(f)), h("span", {}, `p. ${f.page}`)), f.caption && h("small", {}, f.caption));
}

function showFigure(f) {
  const named = /\d/.test(f.name || "");
  $("#figure .inner").replaceChildren(
    h("div", { class: "titled" }, h("div", {}, h("h2", { id: "figure-title" }, `${figureName(f)}, page ${f.page}`), h("p", { class: "facts" }, f.title || titleOf(f.doc))), shut("#figure")),
    image(f),
    h("p", { class: "caption" }, f.caption || "No caption was found for this one."),
    f.said?.length ? [h("h3", {}, "What the authors say about it"), f.said.map(text => h("p", { class: "told" }, flat(text)))] : "",
    h("div", { class: "acts" }, h("button", { type: "button", class: "primary", onclick: () => askAbout(f.doc, `Explain ${named ? f.name : `the picture on page ${f.page}`}`) }, `Explain this ${f.name?.startsWith("Table") ? "table" : "picture"}`)),
    f.summary ? h("details", {}, h("summary", {}, "Pagelvo's own guess at this picture, often wrong"), h("p", {}, flat(f.summary))) : "");
  $("#figure").showModal();
}

const shut = selector => h("button", { type: "button", class: "tool", "aria-label": "Close", onclick: () => $(selector).close() }, icon("close"));
for (const dialog of $$("dialog")) dialog.addEventListener("click", event => { if (event.target === dialog) dialog.close(); });

/* Asks about one paper from anywhere: in the open chat when one is in view, else in a new one. */
function askAbout(doc, question) {
  for (const dialog of $$("dialog[open]")) dialog.close();
  if (here() !== "ask") newChat();
  setScope("", doc);
  question ? ask(question) : box.focus();
}

/* ---- answers. explain.py writes a small part of Markdown: headings, lists, bold, pictures and [n] for source n. */
/* A number in brackets is Pagelvo's citation only at the end of a sentence. Anywhere else it belongs to the paper's own reference list. */
const INLINE = /\*\*(.+?)\*\*|\s*\[(\d+(?:\s*,\s*\d+)*)\](?=(?:\s*\[[\d,\s]+\])*\s*(?:[.!?:](?:\s|$)|$))([.!?:]?)|`([^`]+)`/g;
/* The number of a source stays on the line of the word it follows. */
function glue(said, cites) {
  const cut = said.lastIndexOf(" ") + 1, word = said.length - cut < 30 ? said.slice(cut) : "";
  return [said.slice(0, said.length - word.length), word, h("span", { class: "keep" }, word, cites)];
}

function inline(text, sources, open) {
  const out = [];
  let end = 0, last = {};
  for (const m of text.matchAll(INLINE)) {
    const numbers = m[2] ? m[2].split(",").map(Number) : [];
    if (m[2] && !numbers.every(n => n >= 1 && n <= sources.length)) continue;
    const said = text.slice(end, m.index);
    end = m.index + m[0].length;
    if (!m[2]) { out.push(said, m[1] ? h("strong", {}, m[1]) : h("code", {}, m[4])); continue; }
    if (last.key === m[2]) out[last.at] = last.word;        // sentences in a row from one source: its number stands after the last of them
    const [start, word, close] = glue(said + m[3], numbers.map(n => h("button", { type: "button", class: "cite", title: sources[n - 1].where, "aria-label": `Source ${n}: ${sources[n - 1].where}`, onclick: () => open(n) }, String(n))));
    last = { key: m[2], at: out.length + 1, word };
    out.push(start, close);
  }
  return [...out, text.slice(end)];
}

function prose(text, sources, figures, open) {
  return text.trim().split(/\n{2,}/).flatMap(block => {
    const picture = block.match(/^!\[([^\]]*)\]\(figure:(\d+)\)$/), f = picture && figures.find(f => f.id === Number(picture[2]));
    if (picture) return f ? h("figure", {}, h("button", { type: "button", "aria-label": `Enlarge ${picture[1]}`, onclick: () => showFigure(f) }, image(f, picture[1])),
      h("figcaption", {}, h("b", {}, picture[1]), f.title ? ` of ${f.title}` : "")) : [];
    if (block.startsWith("### ")) return h("h3", {}, block.slice(4));
    if (block.startsWith(">")) return h("blockquote", {}, inline(block.replace(/^> ?/gm, ""), sources, open));
    const lines = block.split("\n"), points = lines.filter(line => /^[-*] /.test(line)), rest = lines.filter(line => !/^[-*] /.test(line)).join("\n");
    return [rest && h("p", {}, inline(rest, sources, open)), points.length && h("ul", {}, points.map(line => h("li", {}, inline(line.slice(2), sources, open))))].filter(Boolean);
  });
}

function addTurn(question, label, files = []) {
  const turn = h("article", { class: "turn" }, h("div", { class: "said" }, files.length ? h("div", { class: "files" }, files.map(name => h("div", { class: "file", title: name }, icon("file"), h("span", {}, name)))) : "",
    h("p", { class: "bubble" }, question), label && h("p", { class: "within" }, `In ${label}`)), h("div", { class: "reply" }));
  $("#stream").append(turn);
  return turn;
}

function paintReply(turn, r) {
  const open = n => showSources(r.sources, n), more = r.figures.filter(f => !r.answer.includes(`(figure:${f.id})`));
  const copied = h("button", { type: "button", class: "ghost", onclick: () => copy(plainText(r), copied) }, icon("copy"), "Copy");
  $(".reply", turn).replaceChildren(...[
    r.note && h("p", { class: "aside" }, r.note),
    h("div", { class: "answer" }, prose(r.answer || "Pagelvo returned an empty answer.", r.sources, r.figures, open)),
    more.length && h("div", { class: "gallery" }, more.map(plate)),
    h("div", { class: "actions-row" }, copied, r.sources.length ? h("button", { type: "button", class: "ghost to-sources", onclick: () => open() }, icon("source"), count(r.sources.length, "source")) : "",
      r.doubts.length ? h("details", { class: "doubts" }, h("summary", {}, `${count(r.doubts.length, "sentence")} to check`), h("ul", {}, r.doubts.map(d => h("li", {}, d.sentence, " ", h("span", {}, `(${d.reason})`))))) : ""),
    r.next?.length && h("div", { class: "next", role: "group", "aria-label": "Questions to go on with" }, r.next.map(text => h("button", { type: "button", onclick: () => ask(text) }, text, icon("plus")))),
  ].filter(Boolean));
}

const plainText = r => r.answer.replace(/^### /gm, "").replace(/\*\*/g, "").replace(/^!\[([^\]]*)\].*$/gm, "[$1]") + (r.sources.length ? "\n\nSources\n" + r.sources.map((s, i) => `[${i + 1}] ${s.where}`).join("\n") : "");
async function copy(text, button) {
  try { await navigator.clipboard.writeText(text); }
  catch {        // over plain http from another computer there is no clipboard to write to
    const area = h("textarea", { value: text });
    document.body.append(area);
    area.select();
    document.execCommand("copy");
    area.remove();
  }
  button.replaceChildren(icon("check"), "Copied");
  setTimeout(() => button.replaceChildren(icon("copy"), "Copy"), 1800);
}

/* ---- sources, in a panel that slides in from the right */
let opener;
function showSources(sources, n) {
  opener = document.activeElement;
  $("#sources-title").textContent = count(sources.length, "source");
  $("#sources-list").replaceChildren(...sources.map(source));
  $("#sources").inert = false;
  document.body.classList.add("sources-open");
  const item = $("#sources-list").children[n - 1];
  if (item) { $(".more", item)?.click(); setTimeout(() => reveal(item, true), still.matches ? 0 : 280); }
  else $("#sources-close").focus({ preventScroll: true });
}
function closeSources() {
  if (!document.body.classList.contains("sources-open")) return;
  document.body.classList.remove("sources-open");
  $("#sources").inert = true;
  if (opener?.isConnected) opener.focus({ preventScroll: true });
}
$("#sources").inert = true;
$("#sources-close").addEventListener("click", closeSources);

/* First only the sentences that were used, then the whole passage with them marked in it. */
function source(s, i) {
  const doc = S.docs.find(d => d.id === s.doc), page = s.kind === "note" ? "" : `Page ${s.page_end > s.page ? `${s.page}–${s.page_end}` : s.page}${s.figure || !s.section ? "" : `, ${s.section.replace(/^[\dIVX.]+\s+/, "")}`}`;
  const used = s.parts.filter(([quoted]) => quoted), whole = s.parts.map(([quoted, text]) => quoted ? h("mark", {}, text) : text), first = flat(s.parts.map(([, text]) => text).join("")), brief = used.length ? used.map(([, text], k) => [k ? " … " : "", h("mark", {}, text)]).flat() : [first.slice(0, 260) + (first.length > 260 ? " …" : "")];
  const passage = h("p", { class: "passage" }, brief), longer = !s.figure && (used.length ? s.parts.length > used.length : first.length > 260);
  const more = longer && h("button", { type: "button", class: "more", "aria-expanded": "false", onclick: () => {
    const open = more.getAttribute("aria-expanded") !== "true";
    more.setAttribute("aria-expanded", open);
    more.textContent = open ? "Show less" : "Show the whole passage";
    passage.replaceChildren(...open ? whole : brief);
  } }, "Show the whole passage");
  return h("li", { tabIndex: -1 }, h("div", { class: "top" }, h("span", { class: "index" }, String(i + 1)), h("div", {},
    doc ? h("button", { type: "button", class: "where", onclick: () => showPaper(doc) }, s.title) : h("span", { class: "where" }, s.kind === "note" ? "Your own note" : s.title),
    page && h("span", { class: "page" }, s.figure ? `${s.figure.name || "Picture"}, p` + page.slice(1) : page))),
    s.figure ? [h("button", { type: "button", class: "thumb", "aria-label": `Enlarge ${figureName(s.figure)}`, onclick: () => showFigure(s.figure) }, image(s.figure)), h("p", { class: "passage" }, h("mark", {}, s.figure.caption || figureName(s.figure))), s.figure.said.map(text => h("p", { class: "passage" }, flat(text)))] : passage,
    more);
}

function reveal(item, flash) {
  item.scrollIntoView({ block: "nearest", behavior: still.matches ? "auto" : "smooth" });
  item.focus?.({ preventScroll: true });
  item.classList.remove("flash");
  if (flash) { void item.offsetWidth; item.classList.add("flash"); }
}

/* ---- asking */
const box = $("#question");
const grow = () => { box.style.height = "auto"; box.style.height = Math.min(box.scrollHeight, 220) + "px"; };

function paintWelcome() {
  const { growth: g, starters } = S.status, add = () => $("#attach-files").click();
  $("#welcome").replaceChildren(...g.docs ? [h("h1", {}, "What do you want to understand?"), h("p", { class: "lede" }, `Ask about your ${count(g.docs, "paper")}, or add a PDF to have it explained with its diagrams.`)]
    : [h("h1", {}, "Give Pagelvo something to read"), h("p", { class: "lede" }, "The library is still empty. Add a PDF and ask about it right here.")]);
  $("#starters").replaceChildren(...g.docs ? [...starters, "What can you do?"].map(text => h("button", { type: "button", onclick: () => ask(text) }, text)) : [h("button", { type: "button", onclick: add }, "Add PDFs")]);
  $("#fine").textContent = "Pagelvo explains with sentences from your papers. Click a number to see where one comes from.";
}

function paintComposer() {
  $("#attached").hidden = !S.files.length;
  $("#attached").replaceChildren(...S.files.map(file => h("div", { class: "file", title: file.name }, icon("file"), h("span", {}, file.name),
    h("button", { type: "button", "aria-label": `Remove ${file.name}`, onclick: () => { S.files = S.files.filter(f => f !== file); paintComposer(); box.focus(); } }, icon("close")))));
  box.placeholder = S.noting ? "Write a correction, a definition or a result of your own" : S.files.length ? "What do you want to know about it?" : S.talk.id ? "Ask a follow-up" : "Ask about your papers";
  box.setAttribute("aria-label", S.noting ? "Note" : "Question");
  $("#send").disabled = S.talk.busy || !(box.value.trim() || (S.files.length && !S.noting));
}

function setNoting(on) {
  S.noting = on;
  $("#composer").classList.toggle("noting", on);
  $("#send").replaceChildren(on ? "Save note" : icon("up"));
  on ? $("#send").removeAttribute("aria-label") : $("#send").setAttribute("aria-label", "Ask");
  $("#note").replaceChildren(...on ? ["Cancel"] : [icon("pen"), h("span", {}, "Add note")]);
  $("#attach").hidden = on;
  paintComposer();
}

function attach(list) {
  const pdfs = [...list].filter(file => /\.pdf$/i.test(file.name));
  if (pdfs.length < list.length) toast("Only PDF files can be added.");
  if ([...S.files, ...pdfs].reduce((sum, file) => sum + file.size, 0) > {{upload}}) return toast("That is too much at once. Add these files in smaller batches.");
  S.files.push(...pdfs.filter(a => !S.files.some(b => a.name === b.name && a.size === b.size)));
  paintComposer();
  box.focus();
}

async function ask(question) {
  const talk = S.talk, files = S.files, names = files.map(file => file.name);
  if (talk.busy) return;
  let where = scope();
  talk.busy = true;
  S.files = [];
  const turn = addTurn(question, files.length ? "" : scopeName(), names), reply = $(".reply", turn), start = $("#composer").getBoundingClientRect().top;
  reply.append(h("p", { class: "waiting" }, "Reading your papers"));
  if ($("#view-ask").classList.contains("empty")) {        // the first question: the field glides from the middle to the bottom
    $("#view-ask").classList.remove("empty");
    const way = start - $("#composer").getBoundingClientRect().top;
    if (!still.matches) $("#composer").animate([{ transform: `translateY(${way}px)` }, { transform: "none" }], { duration: 300, easing: "cubic-bezier(.3, .7, .2, 1)" });
  }
  paintComposer();
  turn.scrollIntoView({ behavior: still.matches ? "auto" : "smooth" });
  try {
    if (files.length) {
      const learned = await learnHere(reply, files);
      where = learned.length > 1 ? { docs: learned } : { doc: learned[0] };
      if (S.talk === talk) setScope(S.domain, where.doc, where.docs);
    }
    const r = await api("ask", { question, chat: talk.id, files: names, ...where });
    Object.assign(talk, { id: r.chat.id, title: r.chat.title });
    reply.classList.add("fresh");
    paintReply(turn, r);
    if (S.talk === talk && here() === "ask") history.replaceState(null, "", "#chat/" + talk.id);
    paintPlace();
    refreshChats().catch(error => toast(error.message));
  } catch (error) {
    reply.replaceChildren(h("p", { class: "trouble" }, error.message), h("div", { class: "actions-row" }, h("button", { type: "button", class: "ghost", onclick: () => { turn.remove(); S.files = files; ask(question); } }, "Try again")));
  }
  talk.busy = false;
  paintComposer();
}

/* Reads the PDFs that were added to a question, with its progress in the place of the answer. -> their ids */
async function learnHere(reply, files) {
  const what = h("span", {}, "Uploading"), time = h("span"), detail = h("small"), meter = h("i"), bar = h("div", { class: "meter unknown" }, meter);
  reply.replaceChildren(h("div", { class: "learning", role: "status" }, h("p", {}, what, time), bar, detail));
  let end;
  for await (const job of watch(await api("learn", formData({ domain: "" }, files)))) {
    what.textContent = job.status === "queued" ? "Waiting for another job to finish" : files.length > 1 ? `Reading ${files.length} PDFs and their diagrams` : "Reading the text and the diagrams";
    time.textContent = job.started ? clock(job.seconds) : "";
    const line = job.log.at(-1), step = line?.match(/^\[(\d+)\/(\d+)\]/);
    if (line) detail.textContent = line.replace(/^\[\d+\/\d+\]\s*/, "");
    if (step && step[2] > 1 && step[1] < step[2]) { bar.classList.remove("unknown"); meter.style.width = 100 * step[1] / step[2] + "%"; }
    end = job;
  }
  if (end.status === "error") throw new Error(end.error);
  const { docs, unreadable } = end.result;
  if (!docs.length) throw new Error(`${unreadable.join(", ")} could not be read. The file may be protected by a password or damaged.`);
  if (unreadable.length) toast(`Could not be read: ${unreadable.join(", ")}`);
  await refresh();
  reply.replaceChildren(h("p", { class: "waiting" }, "Putting the explanation together"));
  return docs.map(doc => doc.id);
}

$("#note").addEventListener("click", () => { setNoting(!S.noting); box.focus(); });
$("#attach").addEventListener("click", () => $("#attach-files").click());
$("#attach-files").addEventListener("change", event => { attach(event.target.files); event.target.value = ""; });
box.addEventListener("input", () => { grow(); paintComposer(); });
box.addEventListener("paste", event => { if (event.clipboardData.files.length) { event.preventDefault(); attach(event.clipboardData.files); } });
box.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); if (!$("#send").disabled) $("#composer").requestSubmit(); }
});
$("#composer").addEventListener("submit", async event => {
  event.preventDefault();
  const text = box.value.trim();
  if (S.noting) {
    try { await api("note", { text, doc: S.doc }); } catch (error) { return toast(error.message); }
    toast(S.doc ? "Note saved to this paper. Pagelvo will cite it as your own note." : "Note saved. Pagelvo will cite it as your own note.");
    setNoting(false);
  } else ask(text || (S.files.length > 1 ? "Summarise these papers" : "Summarise this paper"));
  box.value = "";
  grow();
  paintComposer();
});
setNoting(false);

const view = $("#view-ask");
const followEnd = () => { $("#down").hidden = view.classList.contains("empty") || view.scrollHeight - view.scrollTop - view.clientHeight < 240; };
view.addEventListener("scroll", followEnd, { passive: true });
new ResizeObserver(followEnd).observe($("#stream"));
$("#down").addEventListener("click", () => view.scrollTo({ top: view.scrollHeight, behavior: still.matches ? "auto" : "smooth" }));

/* PDFs can be dropped anywhere on a chat. Elsewhere a stray PDF must at least not replace the page. */
let leaving;
addEventListener("dragover", event => {
  event.preventDefault();
  if (here() !== "ask" || !event.dataTransfer.types.includes("Files")) return;
  view.classList.add("dropping");
  clearTimeout(leaving);
  leaving = setTimeout(() => view.classList.remove("dropping"), 150);
});
addEventListener("drop", event => {
  event.preventDefault();
  view.classList.remove("dropping");
  if (here() === "ask" && event.dataTransfer.files.length) { setNoting(false); attach(event.dataTransfer.files); }
});

/* ---- research */
const MODES = {
  gaps: { title: "Patterns and loopholes", lede: "What the papers in a domain do, and where they say it falls short.", hint: "Domain, topic or question. Leave empty for the whole library", run: "Find patterns", field: "target" },
  plan: { title: "Design plan", lede: "The methods your papers offer for a goal, and the limits you would have to design around.", hint: "What do you want to build or defend?", run: "Draft plan", field: "goal" },
  deep: { title: "Deep cross-document research", lede: "Reads section by section, matches topics across papers and books, compares evidence, and proposes testable ideas.", hint: "Topic, question or domain. Leave empty for the whole library", run: "Run deep research", field: "target" },
  timeline: { title: "Live sector feed & evolution timeline", lede: "Compares how a sector started, what modern papers and today's AI news show, and what is feasible next.", hint: "Sector or topic (e.g. transformers, jailbreak defenses, interpretability)", run: "Show timeline", field: "sector" },
};
function setMode(mode) {
  const m = MODES[S.mode = mode];
  $("#research-title").textContent = m.title;
  $("#research-lede").textContent = m.lede;
  $("#target").placeholder = m.hint;
  $("#target").setAttribute("aria-label", m.hint);
  $("#target").setAttribute("list", mode === "gaps" || mode === "timeline" ? "domain-names" : "");
  $("#sync-live").hidden = mode !== "timeline";
  $("#run").textContent = m.run;
  for (const name in MODES) $("#report-" + name).hidden = name !== mode;
}
$("#limit").replaceChildren(...[4, 5, 6, 7, 8, 9, 10, 11, 12].map(n => h("option", { value: n, selected: n === 8 }, `${n} papers`)));
for (const radio of $$("input[name=mode]")) radio.addEventListener("change", () => setMode(radio.value));
setMode("gaps");

$("#sync-live").addEventListener("click", async () => {
  const sector = $("#target").value.trim() || "artificial intelligence";
  try { follow(await api("live", { sector, max_papers: 4, max_news: 3 })); }
  catch (error) { toast(error.message); }
});

$("#research").addEventListener("submit", async event => {
  event.preventDefault();
  const mode = S.mode, target = $("#target").value.trim(), report = $("#report-" + mode);
  if ((mode === "plan" || mode === "timeline") && !target) { toast(`Describe a ${mode === "plan" ? "goal" : "sector"} first.`); return $("#target").focus(); }
  $("#run").disabled = true;
  report.setAttribute("aria-busy", "true");
  if (!report.children.length) report.replaceChildren(h("p", { class: "waiting" }, "Reading and comparing the papers"));
  try { report.replaceChildren(...findings(report, mode, await api(mode, { [MODES[mode].field]: target, limit: Number($("#limit").value) }))); }
  catch (error) { report.replaceChildren(h("p", { class: "trouble" }, error.message)); }
  report.removeAttribute("aria-busy");
  $("#run").disabled = false;
});

function findings(report, mode, r) {
  if (!r.papers.length) return [h("p", { class: "none" }, "There are no papers to compare yet. Add some in the library first.")];
  /* These sentences may carry the paper's own reference numbers, but the last bracket is always Pagelvo's citation. */
  const citeText = text => {
    const line = flat(text).replace(/^[•●▪◦‣∙·]\s*/, "");
    const parts = line.split(/(\[\d+\])/g);
    return parts.map(part => {
      const m = part.match(/^\[(\d+)\]$/);
      if (!m) return part;
      const n = Number(m[1]), cited = r.sources[n - 1];
      if (!cited) return part;
      return h("button", { type: "button", class: "cite", title: cited.title, "aria-label": `Source ${n}: ${cited.title}`, onclick: () => reveal($$(".refs li", report)[n - 1], true) }, n);
    });
  };
  const point = text => {
    const line = flat(text).replace(/^[•●▪◦‣∙·]\s*/, ""), [, said, n] = line.match(/^(.*?)\s*\[(\d+)\]\.?$/) || [], cited = r.sources[n - 1];
    if (!cited) return h("li", {}, ...citeText(line));
    const paper = cited.kind !== "note" && cited.title.split(":")[0];
    const cite = h("button", { type: "button", class: "cite", title: cited.title, "aria-label": `Source ${n}: ${cited.title}`, onclick: () => reveal($$(".refs li", report)[n - 1], true) }, n);
    const [start, , close] = glue(/[.!?]$/.test(said) ? said : `${said}.`, cite);
    return h("li", {}, paper && h("strong", {}, paper.length > 64 ? paper.slice(0, 60).replace(/\s+\S*$/, "") + " …" : paper, ": "), start, close);
  };
  const section = (title, points) => [h("h2", {}, title), points.length ? h("ul", { class: "points" }, points.map(point)) : h("p", { class: "none" }, "These papers state nothing Pagelvo could quote here.")];
  const refs = [
    h("h2", {}, "Referenced sources"),
    h("ol", { class: "refs" }, r.sources.map((s, i) => {
      const doc = S.docs.find(d => d.title === s.title);
      return h("li", {}, h("span", { class: "index" }, String(i + 1)), h("div", {},
        doc ? h("button", { type: "button", class: "where", onclick: () => showPaper(doc) }, s.title) : h("span", {}, s.kind === "note" ? "Your own note" : s.title),
        s.section && s.kind === "section" && [", ", h("span", {}, s.section)],
        s.year && [", ", h("span", {}, String(s.year))],
        s.kind !== "note" && [", ", h("span", { class: "page" }, `p. ${s.page}`)], h("span", { class: "kind" }, ` (${s.source_type || s.kind})`)));
    }))];
  if (mode === "timeline") {
    const eraCard = item => h("div", { class: "deep-card" },
      h("h3", {}, `${item.title} (${item.year}, ${item.source_type})`),
      h("p", { class: "deep-meta" }, `Section: ${item.section}`),
      h("p", {}, ...citeText(`${item.summary} [${item.cite}]`)),
      item.limits && h("p", {}, h("strong", {}, "Open limit: "), item.limits));
    return [
      h("p", { class: "summary" }, `${count(r.papers.length, "source")} across ${r.year_span} for `, h("strong", {}, r.sector)),
      h("h2", {}, "1. Origin — how it was made"),
      ...(r.origin.length ? r.origin.map(eraCard) : [h("p", { class: "none" }, "No foundational sources found yet.")]),
      h("h2", {}, "2. Modern day — what today has"),
      ...(r.modern.length ? r.modern.map(eraCard) : [h("p", { class: "none" }, "No recent papers or live updates yet. Click 'Sync live updates' to fetch today's papers and news.")]),
      h("h2", {}, "3. Origin ↔ Today comparison"),
      ...(r.evolution.length ? r.evolution.map(m => h("div", { class: "deep-card" },
        h("h3", {}, `${m.a.title.split(":")[0]} (${m.a.year || "?"}) → ${m.b.title.split(":")[0]} (${m.b.year || "?"})`),
        h("p", { class: "deep-meta" }, `Match ${(m.similarity * 100).toFixed(0)}% · Relation: ${m.evaluation.relation}`),
        ...m.evaluation.agreements.map(a => h("p", {}, h("strong", {}, "Carried forward: "), ...citeText(a))),
        ...m.evaluation.disagreements.map(d => h("p", {}, h("strong", {}, "Changed / tension: "), ...citeText(d))),
        h("p", {}, h("strong", {}, "Stronger evidence: "), ...citeText(m.evaluation.stronger_evidence)),
      )) : [h("p", { class: "none" }, "Add more foundational and recent sources to compare across eras.")]),
      h("h2", {}, "4. Feasible future directions"),
      ...(r.future.length ? r.future.map(idea => h("div", { class: "deep-card" },
        h("h3", {}, idea.title),
        h("p", {}, h("strong", {}, "Idea: "), ...citeText(idea.idea)),
        h("p", {}, h("strong", {}, "Reasoning: "), ...citeText(idea.reasoning)),
        h("p", {}, h("strong", {}, "How to test: "), ...citeText(idea.how_to_test)),
      )) : [h("p", { class: "none" }, "No cross-era method + gap bridges found yet.")]),
      h("p", { class: "hint" }, r.disclaimer),
      ...refs,
    ];
  }
  if (mode === "deep") {
    return [
      h("p", { class: "summary" }, `${count(r.papers.length, "paper")} · ${r.sections_studied} sections studied for `, h("strong", {}, r.scope === "library" ? "the whole library" : r.scope)),
      h("h2", {}, "Matched chapters & sections across papers"),
      ...(r.matches.length ? r.matches.map(m => h("div", { class: "deep-card" },
        h("h3", {}, `${m.a.title.split(":")[0]} (${m.a.section}, p. ${m.a.pages}) ↔ ${m.b.title.split(":")[0]} (${m.b.section}, p. ${m.b.pages})`),
        h("p", { class: "deep-meta" }, `Topic match ${(m.similarity * 100).toFixed(0)}% · Relation: ${m.evaluation.relation} · Shared: ${m.shared_concepts.join(", ") || "concept overlap"}`),
        ...m.evaluation.agreements.map(a => h("p", {}, h("strong", {}, "Agree: "), ...citeText(a))),
        ...m.evaluation.disagreements.map(d => h("p", {}, h("strong", {}, "Contrast: "), ...citeText(d))),
        h("p", {}, h("strong", {}, "Stronger evidence: "), ...citeText(m.evaluation.stronger_evidence)),
        ...m.evaluation.uncovered_gaps.map(g => h("p", {}, h("strong", {}, "Uncovered gap: "), ...citeText(g))),
      )) : [h("p", { class: "none" }, "No strong cross-document section matches found for this query.")]),
      h("h2", {}, "Candidate new ideas (for team verification)"),
      ...(r.hypotheses.length ? r.hypotheses.map(idea => h("div", { class: "deep-card" },
        h("h3", {}, idea.title),
        h("p", {}, h("strong", {}, "Idea: "), ...citeText(idea.idea)),
        h("p", {}, h("strong", {}, "Reasoning: "), ...citeText(idea.reasoning)),
        h("p", {}, h("strong", {}, "How to test: "), ...citeText(idea.how_to_test)),
      )) : [h("p", { class: "none" }, "No cross-document method + gap bridges could be formed from these sections.")]),
      h("p", { class: "hint" }, r.disclaimer),
      ...refs,
    ];
  }
  return [
    h("p", { class: "summary" }, `${count(r.papers.length, "paper")} read for `, h("strong", {}, r.goal || (r.scope === "library" ? "the whole library" : r.scope))),
    ...section(mode === "gaps" ? "Existing patterns" : "Existing approaches", r.patterns || r.approaches),
    ...section("Documented loopholes and constraints", r.gaps || r.loopholes),
    ...(r.notes?.length ? section("Your notes", r.notes) : []),
    ...refs,
  ];
}

/* ---- library */
function paintLibrary() {
  const focus = document.activeElement, line = focus?.closest("#docs tr"), spot = line && $$("input, button", line).indexOf(focus);
  if (focus?.matches(".domain") && focus.value !== focus.defaultValue) {       // never pull a half-typed name away
    focus.addEventListener("blur", () => setTimeout(paintLibrary), { once: true });
    return;
  }
  const { growth: g, neural: n } = S.status, left = g.figures - g.studied, words = $("#find").value.toLowerCase().split(/\s+/);
  $("#library-lede").textContent = `${count(g.docs, "document")}, ${count(g.pages, "page")}, ${count(g.figures, "figure")}`;
  $("#study").replaceChildren("Study unanalysed figures", h("span", {}, num(left)));
  $("#study").disabled = !left || !(n.stage >= 1);
  $("#study").title = !left ? "Every figure has been studied." : n.stage >= 1 ? "" : "Needs a checkpoint of Stage 1 or later.";
  const shown = S.docs.filter(d => (!S.domain || d.domain === S.domain) && words.every(word => `${d.title} ${d.file}`.toLowerCase().includes(word)));
  $("#docs").replaceChildren(...shown.map(row));
  if (line) $$("input, button", $(`#docs [data-doc="${line.dataset.doc}"]`) || document.createElement("tr"))[spot]?.focus();
  $("#docs").parentElement.hidden = !shown.length;
  $("#no-docs").hidden = !!shown.length;
  $("#no-docs").textContent = S.docs.length ? "No paper matches this search." : "No papers yet. Drop a PDF above to start.";
}

function row(d) {
  const domain = h("input", { class: "domain", defaultValue: d.domain, "aria-label": `Domain of ${d.title}`, list: "domain-names", maxLength: 80 });
  domain.spellcheck = false;
  const save = async () => {
    const name = domain.value.trim();
    if (!name || (name === d.domain && d.taught)) { domain.value = d.domain; return; }
    try { await api("domain", { doc: d.id, domain: name }); } catch (error) { domain.value = d.domain; return toast(error.message); }
    toast(`Filed under ${name}. Re-evaluate to retrain the domain model with it.`);
    domain.defaultValue = domain.value;
    await refresh();
  };
  domain.addEventListener("focus", () => domain.select());        // suggestions are filtered by the field's text, so typing starts afresh
  domain.addEventListener("change", save);
  domain.addEventListener("keydown", event => {
    if (event.key === "Escape") { domain.value = d.domain; domain.blur(); }
    if (event.key === "Enter") { const same = domain.value === d.domain; domain.blur(); if (same) save(); }      // Enter on a guess confirms it
  });
  return h("tr", { "data-doc": d.id }, h("td", { class: "title" }, h("button", { type: "button", onclick: () => showPaper(d) }, d.title)), h("td", { class: "label" }, domain, !d.taught && h("span", { class: "guess", title: "Recognised by Pagelvo. Press Enter in the field to confirm it." }, "guess")),
    h("td", { class: "right" }, num(d.pages)),
    h("td", { class: "actions" }, h("button", { type: "button", class: "ghost", "aria-label": `Ask about ${d.title}`, onclick: () => askAbout(d.id) }, "Ask"),
      h("button", { type: "button", class: "ghost", "aria-label": `Digest of ${d.title}`, onclick: () => showPaper(d) }, "Digest"),
      h("button", { type: "button", class: "ghost forget", "aria-label": `Forget ${d.title}`, onclick: () => forget(d) }, "Forget")));
}

async function forget(d) {
  const text = `Pagelvo loses the text, figures, digest and notes of “${d.title}”.` + (/^https?:/.test(d.file) ? "" : " The PDF file stays on disk, so you can add it again.");
  if (!await sure({ title: "Forget this paper?", text, no: "Keep it", yes: "Forget paper" })) return;
  try { await api("forget", { doc: d.id }); toast("Paper forgotten. Re-evaluate to update the accuracy figures."); } catch (error) { toast(error.message); }
  await refresh();
}

async function showPaper(d) {
  const sheet = $("#paper"), inner = $(".inner", sheet), link = /^https?:/.test(d.file);
  const act = (label, kind, question) => h("button", { type: "button", class: kind, onclick: () => askAbout(d.id, question) }, label);
  const top = [h("div", { class: "titled" }, h("h2", { id: "paper-title" }, d.title), shut("#paper")),
    h("p", { class: "facts" }, `${d.domain}, ${count(d.pages, "page")}, `, link ? h("a", { href: d.file, target: "_blank", rel: "noreferrer" }, d.file) : d.file),
    h("div", { class: "acts" }, act("Explain it", "primary", "Summarise this paper"), act("Evaluate it", "plain", "Evaluate this paper"), act("Ask about it", "plain"))];
  inner.replaceChildren(...top, h("p", { class: "none waiting" }, "Reading the paper"));
  sheet.dataset.doc = d.id;
  if (!sheet.open) sheet.showModal();
  sheet.scrollTop = 0;
  let paper;
  try { paper = await api("digest?doc=" + encodeURIComponent(d.id)); }
  catch (error) { if (sheet.dataset.doc === d.id) inner.replaceChildren(...top, h("p", { class: "none trouble" }, error.message)); return; }
  if (sheet.dataset.doc !== d.id) return;        // another paper was opened meanwhile
  const aspect = ([key, label]) => {
    const a = paper.digest[key], stated = a && a.source;
    return h("div", {}, h("dt", {}, label), h("dd", {}, stated ? flat(a.text).replace(/\s*\[1\](?=\.?$)/, "") : "Not stated"), stated && h("span", {}, `p. ${a.page}`));
  };
  inner.replaceChildren(...top,
    h("dl", { class: "aspects" }, [["problem", "Problem"], ["method", "Method"], ["data", "Data"], ["results", "Results"], ["limits", "Limits"]].map(aspect)),
    h("h3", {}, paper.figures.length ? count(paper.figures.length, "figure or table", "figures and tables") : "No figures or tables"),
    h("div", { class: "gallery" }, paper.figures.map(plate)));
}

for (const radio of $$("input[name=intake]")) radio.addEventListener("change", () => { for (const id of ["upload", "fetch"]) $("#" + id).hidden = id !== radio.value; });
$("#find").addEventListener("input", paintLibrary);
$("#filter").addEventListener("change", event => setScope(event.target.value));
$("#fetch input[type=range]").addEventListener("input", event => { $("#fetch output").value = event.target.value; });

function intake(form, many, start) {
  let files = [];
  const input = $("input[type=file]", form), topic = $("[name=target]", form), drop = $(".drop", form), button = $("button.primary", form), idle = button.textContent;
  const paint = () => {
    $(".chosen", form).replaceChildren(...files.map(file => h("li", {}, h("span", {}, file.name), h("span", { class: "size" }, size(file.size)),
      h("button", { type: "button", class: "ghost", "aria-label": `Remove ${file.name}`, onclick: () => { files = files.filter(f => f !== file); paint(); } }, "Remove"))));
    if (many) { button.disabled = !files.length; button.textContent = files.length ? `Learn ${count(files.length, "PDF")}` : idle; }
    else topic.disabled = !!files.length;
  };
  const add = list => {
    const pdfs = [...list].filter(file => /\.pdf$/i.test(file.name));
    if (pdfs.length < list.length) toast("Only PDF files can be added.");
    files = many ? [...files, ...pdfs.filter(a => !files.some(b => a.name === b.name && a.size === b.size))] : pdfs.slice(0, 1).concat(pdfs.length ? [] : files);
    paint();
  };
  input.addEventListener("change", () => { add(input.files); input.value = ""; });
  drop.addEventListener("dragover", () => drop.classList.add("over"));
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", event => { drop.classList.remove("over"); add(event.dataTransfer.files); });
  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (files.reduce((sum, file) => sum + file.size, 0) > {{upload}}) return toast("That is too much at once. Upload these files in smaller batches.");
    button.disabled = true;
    button.textContent = files.length ? "Uploading" : "Starting";
    try { follow(await start(files, form.elements)); files = []; form.reset(); if (form.elements.max_pdfs) $("output", form).value = form.elements.max_pdfs.value; }
    catch (error) { toast(error.message); }
    button.disabled = false;
    button.textContent = idle;
    paint();
  });
}

function formData(values, files) {
  const data = new FormData();
  for (const [key, value] of Object.entries(values)) data.append(key, value);
  for (const file of files) data.append("files", file, file.name);
  return data;
}
intake($("#upload"), true, (files, f) => api("learn", formData({ domain: f.domain.value }, files)));
intake($("#fetch"), false, (files, f) => api("research", formData({ target: f.target.value, domain: f.domain.value, max_pdfs: f.max_pdfs.value }, files)));
for (const name of ["study", "evaluate"]) $("#" + name).addEventListener("click", async () => { try { follow(await api(name, {})); } catch (error) { toast(error.message); } });

/* ---- background jobs */
/* The state of a job, again and again until it has ended. */
async function* watch(job) {
  for (let next = 0, misses = 0; ; ) {
    try { job = await api(`job?id=${job.id}&since=${next}`); misses = 0; next = job.next; }
    catch (error) {
      if (error.status !== 404 && ++misses < 8) { await pause(1500); continue; }
      job = { ...job, log: [], status: "error", error: error.message };
    }
    yield job;
    if (job.status === "done" || job.status === "error") return;
    await pause(700);
  }
}

const STATES = { queued: "Waiting for its turn", running: "Running", done: "Done", error: "Failed" };
async function follow(job) {
  const log = h("div", { class: "log", tabIndex: 0, role: "log", "aria-label": "Progress" }), outcome = h("div", { class: "outcome" });
  const state = h("span", { class: "state" }), time = h("span", { class: "time" }), meter = h("i"), bar = h("div", { class: "meter", hidden: true }, meter);
  const body = h("div", { class: "body" }, log, outcome);
  const fold = h("button", { type: "button", class: "ghost", "aria-expanded": "true", onclick: () => { body.hidden = !body.hidden; fold.textContent = body.hidden ? "Show details" : "Hide details"; fold.setAttribute("aria-expanded", !body.hidden); } }, "Hide details");
  const close = h("button", { type: "button", class: "ghost", hidden: true, onclick: () => { card.remove(); $("#tray").hidden = !$(".job"); } }, "Dismiss");
  const card = h("section", { class: "job" }, bar, h("header", {}, h("span", { class: "dot" }), h("b", {}, job.title), state, time, h("span", { class: "space" }), fold, close), body);
  $("#tray").append(card);
  $("#tray").hidden = false;
  for await (job of watch(job)) {
    card.dataset.status = job.status;
    state.textContent = STATES[job.status];
    time.textContent = job.started ? clock(job.seconds) : "";
    const atEnd = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
    log.append(...job.log.map(line => h("div", { class: /MISSING|SKIPPED/.test(line) ? "miss" : "" }, line)));
    if (atEnd) log.scrollTop = log.scrollHeight;
    if (job.log.length) {
      const step = job.log.at(-1).match(/^\[(?:Study )?(\d+)\/(\d+)\]/);      // the steps after the last file have no known length
      bar.hidden = !step;
      if (step) meter.style.width = 100 * step[1] / step[2] + "%";
    }
  }
  bar.hidden = true;
  close.hidden = false;
  outcome.replaceChildren(...result(job));
  await refresh().catch(error => toast(error.message));
}

function result({ status, error, result: r }) {
  if (status === "error") return [h("p", { class: "trouble" }, error)];
  if ("domain_acc" in r) return [h("dl", {}, h("dt", {}, pct(r.domain_acc)), h("dd", {}, "domain accuracy"), h("dt", {}, pct(r.retrieval_acc)), h("dd", {}, "retrieval accuracy")),
    h("p", { class: "none" }, r.changed ? "Added to the growth history." : "Nothing changed since the last snapshot.")];
  const rows = [[r.pdfs_learned, "PDF learned", "PDFs learned"], [r.already_known || null, "already in the library", "already in the library"], [r.web_docs || null, "web page saved", "web pages saved"],
    [r.figures_extracted, "figure extracted", "figures extracted"], [r.figures_studied, "figure studied", "figures studied"]].filter(([n]) => n != null);
  const list = (title, names) => names?.length ? [h("h3", {}, title), h("ul", {}, names.map(name => h("li", {}, name)))] : [];
  return [h("dl", {}, rows.map(([n, one, many]) => [h("dt", {}, num(n)), h("dd", {}, n === 1 ? one : many)])),
    r.docs?.length === 1 && h("div", { class: "acts" }, h("button", { type: "button", class: "plain", onclick: () => askAbout(r.docs[0].id, "Summarise this paper") }, "Explain this paper")),
    ...list("Could not be read", r.unreadable), ...list("No open PDF found", r.missing)].filter(Boolean);
}

/* ---- evaluation */
function paintEvaluation() {
  const { growth: g, neural: n, stages, domains, history, tested, correct } = S.status;
  const meter = share => { const fill = h("i"); fill.style.width = 100 * (share || 0) + "%"; return h("div", { class: "meter foot-line" }, fill); };
  const cell = (label, value, note, foot) => h("div", { class: "cell" }, h("h3", {}, label), h("p", { class: "value" }, value), h("p", { class: "note" }, note), foot);
  const specs = n.loaded ? [["Parameters", num(n.params)], ["Width (d_model)", num(n.d_model)], ["Layers", num(n.layers)], ["Vocabulary", num(n.vocab_size)], ["Trained at", `Stage ${n.stage}`], ["Runs on", n.device.split(":")[0].toUpperCase()]] : [];
  const most = Math.max(1, ...domains.map(d => d.docs));
  const share = d => { const fill = h("i"); fill.style.width = 100 * d.docs / most + "%"; return h("div", {}, fill); };
  $("#evaluation").replaceChildren(
    h("h1", {}, "Evaluation"),
    h("p", { class: "lede" }, history.length ? `Last snapshot ${when(history[0].ts)}` : "No snapshot yet. Re-evaluate in the library to record the first one."),
    h("div", { class: "cells" },
      cell("Stage", String(g.stage), g.stage_name, h("ol", { class: "ladder foot-line", "aria-label": "Growth stages" }, stages.map((name, i) => h("li", { class: i <= g.stage ? "reached" : "", title: `Stage ${i}: ${name}` })))),
      cell("Domain accuracy", pct(g.domain_acc), tested ? `${correct} of ${tested} papers recognised while hidden from training` : "Needs two domains with two papers each", meter(g.domain_acc)),
      cell("Retrieval accuracy", pct(g.retrieval_acc), "Sampled passages that find their own paper in the top five", meter(g.retrieval_acc)),
      cell("Figures studied", num(g.studied), `of ${num(g.figures)} extracted`, meter(g.figures ? g.studied / g.figures : 0)),
      h("div", { class: "cell all" }, h("h3", {}, "Neural checkpoint"), n.loaded ? h("dl", { class: "specs" }, specs.map(([label, value]) => h("div", {}, h("dt", {}, label), h("dd", {}, value))))
        : h("p", { class: "note" }, "None loaded. Pagelvo then finds its sentences by their words alone, until you train one with train.py."))),
    h("section", { class: "part" }, h("h2", {}, "Papers per domain"), domains.length ? h("ul", { class: "bars" }, domains.map(d => h("li", { title: `${pct(d.docs / g.docs)} of the library` }, h("span", {}, d.name), share(d), h("span", { class: "right" }, num(d.docs)))))
      : h("p", { class: "none" }, "No papers yet.")),
    h("section", { class: "part" }, h("h2", {}, "Growth history"), history.length ? h("div", { class: "scroller" }, h("table", { class: "history" },
      h("thead", {}, h("tr", {}, h("th", {}, "Recorded"), h("th", {}, "Stage"), ["Docs", "Pages", "Figures studied", "Local params", "Neural params", "Domain", "Retrieval"].map(name => h("th", { class: "right" }, name)))),
      h("tbody", {}, history.map(e => h("tr", {}, h("td", {}, when(e.ts)), h("td", {}, `${e.stage} ${e.stage_name}`),
        [num(e.docs), num(e.pages), num(e.studied), num(e.local_params), num(e.neural_params), pct(e.domain_acc), pct(e.retrieval_acc)].map(value => h("td", { class: "right" }, value)))))))
      : h("p", { class: "none" }, "Every evaluation that changes something is recorded here.")));
}

/* ---- frame */
const VIEWS = { ask: "Ask", research: "Research", library: "Upload & Library", evaluation: "Evaluation" };
function here() {
  const place = location.hash.slice(1).split("/")[0];
  return place in VIEWS ? place : "ask";
}

function paintPlace() {
  const place = here(), title = place === "ask" ? S.talk.title : VIEWS[place];
  $("#here span").textContent = title || "New chat";
  $("#here").disabled = !(place === "ask" && S.talk.id);
  document.title = `${title || "New chat"} | {{name}}`;
  paintChats();
  paintComposer();
}

function route() {
  const place = here(), id = location.hash.startsWith("#chat/") && location.hash.slice(6);
  for (const name in VIEWS) $("#view-" + name).hidden = name !== place;
  for (const link of $$("nav a")) link.dataset.view === place ? link.setAttribute("aria-current", "page") : link.removeAttribute("aria-current");
  menu(false);
  if (place !== "ask") closeSources();
  if (id && id !== S.talk.id) openChat(id);
  else if (place === "ask" && S.talk.id && !id) history.replaceState(null, "", "#chat/" + S.talk.id);        // back from the library: the chat is still open
  paintPlace();
  if (place === "ask" && !narrow.matches) box.focus({ preventScroll: true });
}

/* The sidebar: pushed aside on a wide screen, and remembered. On a narrow one it lies over the page. */
function menu(open) {
  document.body.classList.toggle("menu-open", open);
  paintSide();
}
function paintSide() {
  const open = narrow.matches ? document.body.classList.contains("menu-open") : !document.documentElement.classList.contains("side-closed");
  for (const button of $$("[data-side]")) {
    button.setAttribute("aria-expanded", open);
    button.setAttribute("aria-label", open ? "Close sidebar" : "Open sidebar");
    button.title = `${open ? "Close" : "Open"} sidebar (Ctrl+Shift+S)`;
  }
}
function toggleSide() {
  if (narrow.matches) return menu(!document.body.classList.contains("menu-open"));
  keep("side", document.documentElement.classList.toggle("side-closed") ? "closed" : "open");
  paintSide();
  if ($(".side").contains(document.activeElement) || document.activeElement.closest("[data-side]")) $(document.documentElement.classList.contains("side-closed") ? ".topbar [data-side]" : ".brand [data-side]").focus();
}
function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  $("#theme").replaceChildren(icon(theme === "dark" ? "light" : "dark"));
  $("#theme").setAttribute("aria-label", theme === "dark" ? "Switch to light mode" : "Switch to dark mode");
  $("#theme").title = theme === "dark" ? "Light mode" : "Dark mode";
}
for (const button of $$("[data-side]")) button.addEventListener("click", toggleSide);
for (const button of $$("[data-new]")) button.addEventListener("click", newChat);
$("[data-new]").title = "New chat (Ctrl+Shift+O)";
$("#here").addEventListener("click", () => chatMenu({ id: S.talk.id, title: S.talk.title }, $("#here")));
$("#theme").addEventListener("click", () => { setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"); keep("theme", document.documentElement.dataset.theme); });
$("#domains-box").addEventListener("toggle", () => keep("domains", $("#domains-box").open ? "open" : "closed"));
$("#browse").addEventListener("scroll", () => $("#browse").classList.toggle("scrolled", $("#browse").scrollTop > 0), { passive: true });
$("#scrim").addEventListener("click", () => menu(false));
narrow.addEventListener("change", () => menu(false));
addEventListener("keydown", event => {
  const key = event.key.toLowerCase(), typing = event.target.closest?.("input, textarea, select, dialog");
  if ((event.ctrlKey || event.metaKey) && event.shiftKey && (key === "s" || key === "o")) { event.preventDefault(); key === "s" ? toggleSide() : newChat(); }
  else if (key === "escape" && !$("dialog[open]") && !$(":popover-open")) { menu(false); closeSources(); }
  else if (key === "/" && !typing && here() === "ask") { event.preventDefault(); box.focus(); }
});
addEventListener("hashchange", route);

try { $("#domains-box").open = localStorage.getItem("pagelvo-domains") === "open"; } catch { /* private window: closed */ }
setTheme(document.documentElement.dataset.theme);
const ready = refresh();
route();
ready.then(refreshChats).then(paintPlace).then(() => api("jobs")).then(({ jobs }) => jobs.filter(job => job.status === "queued" || job.status === "running").forEach(follow))
  .catch(error => $("#welcome").replaceChildren(h("p", { class: "trouble" }, error.message)));
</script>
</body>
</html>
"""


def main():
    options = argparse.ArgumentParser(description=f"{NAME} in the browser.")
    options.add_argument("--host", default="127.0.0.1", help="address to listen on (default: only this computer)")
    options.add_argument("--port", type=int, default=7860)
    options = options.parse_args()
    try:
        server = Server(options.host, options.port)       # before the model is loaded: a taken port is known at once
    except (OSError, OverflowError) as e:
        sys.exit(f"Cannot listen on {options.host}:{options.port}: {e}. Try another --port.")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        print(f"Loading {NAME}", flush=True)
        server.api = Api(Library())
        starters(server.api.lib)        # looks through the whole library once, so the first page does not have to wait for it
        if not server.private:
            print("Anyone who can reach this address can read and change the library: there is no password.", flush=True)
        host = f"[{options.host}]" if ":" in options.host else options.host
        print(f"{NAME} is ready at http://{host}:{server.server_port} (Ctrl+C stops it)", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        print(f"\n{NAME} stopped")
    finally:
        server.server_close()
        for worker in multiprocessing.active_children():        # PDFs still being read must not keep the program alive
            worker.terminate()


if __name__ == "__main__":
    main()
