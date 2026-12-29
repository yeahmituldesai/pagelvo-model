"""Deep cross-document research engine for Pagelvo (100% local & from-scratch).

Implements the 5-step deep research workflow on top of Pagelvo's Library and PagelvoNet:
  1. Read chapter/section by chapter/section and save structured notes (claims, methods, results, limits, diagrams).
  2. Match chapters/sections across different papers and books even when wording differs.
  3. Evaluate matched pairs (agreements, disagreements, stronger evidence, uncovered gaps).
  4. Form candidate new ideas/hypotheses from cross-document gaps with sources, reasoning, and test protocols.
  5. Explain in plain, easy language with [n] page citations.
"""
import json
import re
from collections import Counter

import numpy as np

import explain

SKIP_SECTION_RE = re.compile(
    r"^(?:references|bibliography|acknowledg?ments?|appendix\s+checklist|broader\s+impact|ethics\s+statement|reproducibility)\b",
    re.I,
)
METRIC_RE = re.compile(r"\b\d+(?:\.\d+)?\s*%|\b(?:accuracy|f1|asr|auc|bleu|rouge|perplexity|loss|latency|throughput|score|rate)\b", re.I)
RIGOR_RE = re.compile(r"\b(?:ablation|baseline|benchmark|dataset|evaluated|experiment|theorem|proof|bound|confidence|significant|trials?|samples?)\b", re.I)
CONCEPT_RE = re.compile(r"\b(?:[a-z][a-z0-9-]{3,}|[A-Z]{2,}[a-z0-9-]*)\b")
CONTRAST_RE = re.compile(r"\b(?:however|unlike|whereas|contrast|fail|fails|failed|failure|cannot|unable|degrade|worse|vulnerable|conflict|limitation|drawback|instead|cost|overhead)\b", re.I)
SPECULATIVE_RE = re.compile(r"\b(?:future work|may|might|could|conjecture|intuitively|preliminary|unexplored|open question)\b", re.I)
STOP_WORDS = set(
    "a an and are as at be been but by can could did do does for from had has have how i if in into is it its me more most not of on or "
    "our paper show shows so such than that the their them then there these they this to use used uses using was we were what when where which "
    "who why will with would you your about between each every also explain describe tell give find section chapter figure table results method "
    "approach proposed shown based model models".split()
)


def ensure_schema(lib):
    """Create the section_notes table in library.db if it does not exist yet."""
    with lib.lock, lib.db:
        lib.db.execute(
            """
            create table if not exists section_notes(
                id integer primary key,
                doc text,
                section text,
                page_start int,
                page_end int,
                claims text,
                methods text,
                results text,
                limits text,
                diagrams text,
                plain_summary text,
                keywords text,
                evidence_score real,
                vec blob,
                embedder text,
                unique(doc, section)
            )
            """
        )
        lib.db.execute("create index if not exists section_notes_doc on section_notes(doc)")


def heuristic_evidence_score(text):
    """Deterministic empirical rigor score in [0, 1] used both at inference and as training signal for ev_head."""
    if not text or not text.strip():
        return 0.0
    metrics = len(METRIC_RE.findall(text))
    rigor = len(RIGOR_RE.findall(text))
    digits = len(re.findall(r"\b\d+(?:\.\d+)?\b", text))
    limits = len(CONTRAST_RE.findall(text))
    spec = len(SPECULATIVE_RE.findall(text))
    raw = 0.20 + min(0.32, 0.09 * metrics) + min(0.28, 0.07 * rigor) + min(0.14, 0.03 * digits) - min(0.12, 0.04 * spec)
    if limits and metrics == 0 and rigor == 0:
        raw -= 0.08
    return round(float(max(0.05, min(0.98, raw))), 4)


def _clean_sentences(rows, seen_vocab):
    return explain.read(rows, (), seen_vocab)


def _clip(text, limit=220):
    """Clip cleanly on a sentence or word boundary without cutting mid-word."""
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    sent_end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    if sent_end >= limit // 2:
        return cut[:sent_end + 1].strip()
    word_end = cut.rfind(" ")
    return (cut[:word_end] if word_end > limit // 3 else cut).rstrip(" ,;:") + "…"


def _pick_aspect(ev, aspect, floor, n=2, avoid_re=None):
    def scorer(s):
        val = ev.sign(aspect, 0.7)(s)
        if avoid_re and avoid_re.search(s.text):
            val -= 0.9
        return val
    picked = ev.pick(scorer, n=n, need=0.0, floor=floor, run=2)
    return " ".join(s.text.strip() for s in picked).strip()


def _extract_keywords(text, title="", top_n=14):
    title_words = {w.lower() for w in CONCEPT_RE.findall(title)}
    counts = Counter()
    for w in CONCEPT_RE.findall(text):
        lw = w.lower()
        if lw in STOP_WORDS or len(lw) < 3:
            continue
        counts[lw] += 2 if lw in title_words else 1
    return [w for w, _ in counts.most_common(top_n)]


def _section_note_from_rows(lib, doc_row, section_name, sec_rows, fig_rows, shelf):
    """Build structured note fields for one section/chapter of a document."""
    page_start = min(r["page"] for r in sec_rows)
    page_end = max(r["page_end"] for r in sec_rows)
    joined_text = "\n".join(r["text"] for r in sec_rows)
    q = explain.Question(f"Summarise {section_name}", shelf, [doc_row["id"]])
    sents = _clean_sentences(sec_rows, shelf.seen)
    ev = explain.Evidence(q, sents)

    claims = _pick_aspect(ev, "found", floor=0.4, n=2) or _pick_aspect(ev, "problem", floor=0.4, n=2)
    methods = _pick_aspect(ev, "did", floor=0.35, n=2, avoid_re=SPECULATIVE_RE) or _pick_aspect(ev, "how", floor=0.4, n=2, avoid_re=SPECULATIVE_RE)
    results = _pick_aspect(ev, "result", floor=0.6, n=2, avoid_re=SPECULATIVE_RE)
    limits = _pick_aspect(ev, "limit", floor=0.55, n=2)

    if not claims and sents:
        claims = " ".join(s.text.strip() for s in sents[:2])
    if not methods:
        for s in sents:
            if re.search(r"\b(?:propose|introduce|use|train|algorithm|framework|mechanism|architect|layer|method)\b", s.text, re.I):
                methods = s.text.strip()
                break
    if not results:
        for s in sents:
            if METRIC_RE.search(s.text):
                results = s.text.strip()
                break

    sec_figs = []
    for f in fig_rows:
        if page_start <= f["page"] <= page_end:
            meta = json.loads(f["meta"])
            a = meta.get("analysis") or {}
            sec_figs.append(dict(
                id=f["id"],
                page=f["page"],
                label=f"{meta.get('kind', 'Figure')} {meta.get('number', '')}".strip(),
                caption=meta.get("caption", "")[:220],
                summary=a.get("summary", "")[:220],
            ))

    base_summary = " ".join(x for x in (claims, methods, results) if x) or joined_text[:500]
    plain_summary = explain.plain(base_summary[:700], shelf.seen)
    keywords = _extract_keywords(f"{section_name} {joined_text}", doc_row["title"])

    ev_score = heuristic_evidence_score(f"{claims} {methods} {results} {limits}")
    if lib.brain.can_chat() and getattr(lib.brain.engine, "has_research_heads", False):
        neural_ev = lib.brain.engine.score_evidence(f"{section_name}\n{joined_text[:1100]}")
        ev_score = round(0.5 * ev_score + 0.5 * neural_ev, 4)

    return dict(
        doc=doc_row["id"],
        section=section_name,
        page_start=page_start,
        page_end=page_end,
        claims=claims[:600],
        methods=methods[:600],
        results=results[:600],
        limits=limits[:600],
        diagrams=sec_figs,
        plain_summary=plain_summary[:700],
        keywords=keywords,
        evidence_score=ev_score,
        raw_text=joined_text[:1200],
    )


def study_sections(lib, doc=None, force=False, tell=lambda i, n, t: None):
    """Step 1: Read each document chapter-by-chapter / section-by-section and persist structured notes."""
    ensure_schema(lib)
    docs = lib.rows("select id, title, domain from docs" + (" where id=?" if doc else ""), *([doc] if doc else []))
    if not docs:
        return 0
    shelf = explain.Shelf.of(lib)
    embedder = lib.brain.embedder
    built = 0
    for idx, d in enumerate(docs):
        existing = lib.rows("select id, embedder from section_notes where doc=?", d["id"])
        if existing and not force:
            # Re-embed only if the checkpoint changed since notes were built
            if not lib.brain.can_embed() or all(r["embedder"] == embedder for r in existing):
                continue
        tell(idx, len(docs), f"Studying sections: {d['title'][:50]}")
        items = explain.passages(lib, [d["id"]])
        figs = lib.rows("select id, page, meta from items where doc=? and kind='figure' order by page, id", d["id"])
        grouped = {}
        for r in items:
            sec = (r["section"] or "").strip() or f"Page {r['page']}"
            if SKIP_SECTION_RE.match(sec):
                continue
            grouped.setdefault(sec, []).append(r)

        notes = []
        for sec_name, sec_rows in grouped.items():
            total_len = sum(len(x["text"]) for x in sec_rows)
            if total_len < 160:
                continue
            notes.append(_section_note_from_rows(lib, d, sec_name, sec_rows, figs, shelf))

        vecs = None
        if notes and lib.brain.can_embed():
            texts = [f"{d['title']} | {n['section']}\n{n['plain_summary']} {' '.join(n['keywords'])}" for n in notes]
            vecs = lib.brain.embed(texts)

        with lib.lock, lib.db:
            if force:
                lib.db.execute("delete from section_notes where doc=?", (d["id"],))
            for i, n in enumerate(notes):
                vec_blob = vecs[i].tobytes() if vecs is not None else None
                lib.db.execute(
                    """
                    insert into section_notes(
                        doc, section, page_start, page_end, claims, methods, results, limits,
                        diagrams, plain_summary, keywords, evidence_score, vec, embedder
                    ) values(?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    on conflict(doc, section) do update set
                        page_start=excluded.page_start,
                        page_end=excluded.page_end,
                        claims=excluded.claims,
                        methods=excluded.methods,
                        results=excluded.results,
                        limits=excluded.limits,
                        diagrams=excluded.diagrams,
                        plain_summary=excluded.plain_summary,
                        keywords=excluded.keywords,
                        evidence_score=excluded.evidence_score,
                        vec=excluded.vec,
                        embedder=excluded.embedder
                    """,
                    (
                        n["doc"], n["section"], n["page_start"], n["page_end"],
                        n["claims"], n["methods"], n["results"], n["limits"],
                        json.dumps(n["diagrams"], ensure_ascii=False), n["plain_summary"],
                        json.dumps(n["keywords"], ensure_ascii=False), n["evidence_score"],
                        vec_blob, embedder,
                    ),
                )
        built += len(notes)
    return built


def _load_section_notes(lib, docs):
    """Fetch persisted section notes for the given list of doc ids."""
    if not docs:
        return []
    marks = ",".join("?" * len(docs))
    rows = lib.rows(
        f"select s.*, d.title, d.domain, d.published_year, d.published_at, coalesce(d.source_type, 'paper') source_type "
        f"from section_notes s join docs d on d.id=s.doc where s.doc in ({marks}) order by s.doc, s.page_start, s.id",
        *docs,
    )
    for r in rows:
        r["diagrams"] = json.loads(r["diagrams"] or "[]")
        r["keywords"] = json.loads(r["keywords"] or "[]")
        r["_vec"] = np.frombuffer(r["vec"], dtype=np.float32) if r["vec"] else None
        if r["source_type"] == "live_news":
            r["evidence_score"] = min(float(r["evidence_score"] or 0.3), 0.50)
    return rows


def _section_pair_similarity(a, b):
    """Combine PagelvoNet embedding cosine similarity and keyword Jaccard overlap."""
    kw_a, kw_b = set(a["keywords"]), set(b["keywords"])
    shared = sorted(kw_a & kw_b)
    union = kw_a | kw_b
    jaccard = len(shared) / len(union) if union else 0.0
    cos = 0.0
    if a["_vec"] is not None and b["_vec"] is not None and a["_vec"].shape == b["_vec"].shape:
        cos = float(np.dot(a["_vec"], b["_vec"]))
        cos = max(0.0, min(1.0, cos))
    # Bonus when substantive sections (not just abstracts/intros) share technical terms
    generic = lambda s: bool(re.match(r"^(?:abstract|1\.?\s*introduction|introduction)$", s["section"].strip(), re.I))
    penalty = 0.12 if (generic(a) and generic(b)) else 0.0
    score = (0.55 * cos + 0.45 * min(1.0, jaccard * 2.5)) - penalty if a["_vec"] is not None and b["_vec"] is not None else min(1.0, jaccard * 2.5) - penalty
    return round(max(0.0, score), 4), shared


def match_sections(lib, target=None, limit=8, top_pairs=5, docs=None):
    """Step 2: Match chapters/sections across different documents on the same topic."""
    if docs:
        marks = ",".join("?" * len(docs))
        papers = [dict(r) for r in lib.rows(f"select id, title, domain from docs where id in ({marks})", *docs)]
    else:
        papers = lib._pick_papers(target, limit=limit)
    doc_ids = [p["id"] for p in papers]
    for d in doc_ids:
        study_sections(lib, doc=d)
    notes = _load_section_notes(lib, doc_ids)
    if not notes:
        return papers, [], []

    if target:
        q_terms = {w.lower() for w in CONCEPT_RE.findall(target) if w.lower() not in STOP_WORDS}
        q_vec = lib.brain.embed([target], query=True)[0] if lib.brain.can_embed() else None
        for n in notes:
            kw = set(n["keywords"]) | {w.lower() for w in CONCEPT_RE.findall(n["section"])}
            lex = len(q_terms & kw) / max(1, len(q_terms))
            sem = float(np.dot(n["_vec"], q_vec)) if (q_vec is not None and n["_vec"] is not None and n["_vec"].shape == q_vec.shape) else 0.0
            n["_topic_rel"] = 0.5 * lex + 0.5 * max(0.0, sem)
        # Keep top relevant sections per doc so every paper contributes its most relevant chapters/sections
        by_doc = {}
        for n in notes:
            by_doc.setdefault(n["doc"], []).append(n)
        pool = []
        for lst in by_doc.values():
            lst.sort(key=lambda x: -x["_topic_rel"])
            pool.extend(lst[:4])
    else:
        by_doc = {}
        for n in notes:
            score = n["evidence_score"] + 0.1 * bool(n["methods"]) + 0.1 * bool(n["limits"])
            by_doc.setdefault(n["doc"], []).append((score, n))
        pool = [n for lst in by_doc.values() for _, n in sorted(lst, key=lambda x: -x[0])[:8]]

    candidates = []
    for i in range(len(pool)):
        for j in range(i + 1, len(pool)):
            a, b = pool[i], pool[j]
            if a["doc"] == b["doc"]:
                continue
            sim, shared = _section_pair_similarity(a, b)
            if len(shared) < 2 and sim < 0.28:
                continue
            topic_boost = 0.5 * (a.get("_topic_rel", 0.3) + b.get("_topic_rel", 0.3))
            candidates.append((sim + 0.35 * topic_boost, sim, shared, a, b))

    candidates.sort(key=lambda x: -x[0])
    chosen, seen_pairs, doc_pair_counts, sec_counts = [], set(), Counter(), Counter()
    for _, sim, shared, a, b in candidates:
        key = tuple(sorted([(a["doc"], a["section"]), (b["doc"], b["section"])]))
        doc_pair = tuple(sorted([a["doc"], b["doc"]]))
        sec_a, sec_b = (a["doc"], a["section"]), (b["doc"], b["section"])
        if key in seen_pairs or doc_pair_counts[doc_pair] >= 2 or sec_counts[sec_a] >= 2 or sec_counts[sec_b] >= 2:
            continue
        seen_pairs.add(key)
        doc_pair_counts[doc_pair] += 1
        sec_counts[sec_a] += 1
        sec_counts[sec_b] += 1
        chosen.append(dict(similarity=sim, shared_concepts=shared[:8], a=a, b=b))
        if len(chosen) >= top_pairs:
            break
    return papers, notes, chosen


def _section_text_for_model(n):
    parts = [f"{n['title']} ({n['section']}, p. {n['page_start']}-{n['page_end']}):"]
    for label, key in [("Claims", "claims"), ("Method", "methods"), ("Results", "results"), ("Limits", "limits")]:
        if n[key]:
            parts.append(f"{label}: {n[key]}")
    return "\n".join(parts)


def evaluate_match(lib, match):
    """Step 3: Compare a matched cross-document section pair for agreements, conflicts, evidence strength, and gaps."""
    a, b = match["a"], match["b"]
    text_a = _section_text_for_model(a)
    text_b = _section_text_for_model(b)

    neural_rel = None
    if lib.brain.can_chat() and getattr(lib.brain.engine, "has_research_heads", False):
        neural_rel = lib.brain.engine.classify_relation(text_a, text_b)

    # Agreement: shared concepts supported by claims/methods in both sections
    agreements = []
    if a["methods"] and b["methods"]:
        agreements.append(
            f"Both address {', '.join(match['shared_concepts'][:4]) or 'this topic'}: "
            f"{explain.short_name(a['title'])} ({a['section']}) uses {_clip(explain.plain(a['methods']), 210)} [A] "
            f"while {explain.short_name(b['title'])} ({b['section']}) covers {_clip(explain.plain(b['methods']), 210)} [B]."
        )
    elif a["claims"] and b["claims"]:
        agreements.append(
            f"Aligned focus on {', '.join(match['shared_concepts'][:4]) or 'the same problem'}: "
            f"{_clip(explain.plain(a['claims']), 200)} [A]; similarly, {_clip(explain.plain(b['claims']), 200)} [B]."
        )

    # Disagreements / contrasts: opposing metrics, limits vs claims, or neural disagree signal
    disagreements = []
    a_has_neg = bool(CONTRAST_RE.search(f"{a['claims']} {a['limits']}"))
    b_has_neg = bool(CONTRAST_RE.search(f"{b['claims']} {b['limits']}"))
    if (a["limits"] and b["methods"]) or (b["limits"] and a["methods"]) or (a_has_neg != b_has_neg) or (neural_rel and neural_rel["label"] == "disagree"):
        if a["limits"] and (b["results"] or b["claims"]):
            disagreements.append(
                f"Tension / caveat: {explain.short_name(a['title'])} ({a['section']}) warns that {_clip(explain.plain(a['limits']), 200)} [A], "
                f"whereas {explain.short_name(b['title'])} ({b['section']}) reports {_clip(explain.plain(b['results'] or b['claims']), 200)} [B]."
            )
        if b["limits"] and (a["results"] or a["claims"]):
            disagreements.append(
                f"Counter-constraint: {explain.short_name(b['title'])} ({b['section']}) flags {_clip(explain.plain(b['limits']), 200)} [B], "
                f"which constrains {explain.short_name(a['title'])}'s approach ({_clip(explain.plain(a['results'] or a['claims']), 180)}) [A]."
            )

    # Evidence strength comparison
    sa, sb = a["evidence_score"], b["evidence_score"]
    if abs(sa - sb) < 0.08:
        stronger = f"Comparable evidence strength ({sa:.2f} vs {sb:.2f}): both rely on similar levels of empirical/conceptual support [A][B]."
    elif sa > sb:
        stronger = (
            f"{explain.short_name(a['title'])} ({a['section']}, score {sa:.2f}) has stronger empirical support than "
            f"{explain.short_name(b['title'])} ({b['section']}, score {sb:.2f}) because it includes more concrete results/metrics [A][B]."
        )
    else:
        stronger = (
            f"{explain.short_name(b['title'])} ({b['section']}, score {sb:.2f}) has stronger empirical support than "
            f"{explain.short_name(a['title'])} ({a['section']}, score {sa:.2f}) because it includes more concrete results/metrics [A][B]."
        )

    # Uncovered gaps
    gaps = []
    if a["limits"]:
        gaps.append(f"Unresolved in {explain.short_name(a['title'])} ({a['section']}): {_clip(explain.plain(a['limits']), 210)} [A].")
    if b["limits"]:
        gaps.append(f"Unresolved in {explain.short_name(b['title'])} ({b['section']}): {_clip(explain.plain(b['limits']), 210)} [B].")
    if not a["results"] and not b["results"]:
        gaps.append(f"Neither {a['section']} [A] nor {b['section']} [B] reports quantitative benchmark numbers on {', '.join(match['shared_concepts'][:3]) or 'this subtopic'}.")

    llm_ev = lib.llm.evaluate_sections(a, b, topic=", ".join(match["shared_concepts"][:4])) if getattr(lib, "llm", None) and lib.llm.available() else None
    if llm_ev:
        agreements = llm_ev["agreements"] or agreements
        disagreements = llm_ev["disagreements"] or disagreements
        stronger = llm_ev["stronger_evidence"] or stronger
        gaps = llm_ev["uncovered_gaps"] or gaps

    return dict(
        relation=(neural_rel["label"] if neural_rel else ("complementary" if gaps else "agree")),
        relation_probs=(neural_rel["probs"] if neural_rel else None),
        agreements=agreements,
        disagreements=disagreements,
        stronger_evidence=stronger,
        uncovered_gaps=gaps,
    )


def synthesize_hypotheses(lib, target, matches, evaluations, user_notes, max_ideas=4):
    """Step 4: Propose testable candidate research ideas from cross-document gaps and complementary methods."""
    ideas, seen_keys = [], set()
    for m, ev in zip(matches, evaluations):
        if len(ideas) >= max_ideas:
            break
        a, b = m["a"], m["b"]
        # Pick direction: strong method from one side + unresolved limit from the other side
        pairs = []
        if a["methods"] and b["limits"]:
            pairs.append((a, b))
        if b["methods"] and a["limits"]:
            pairs.append((b, a))
        for src_m, src_g in pairs:
            key = (src_m["doc"], src_m["section"], src_g["doc"], src_g["section"])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            concept = ", ".join(m["shared_concepts"][:3]) or (target or "this safety problem")
            method_plain = _clip(explain.plain(src_m["methods"]), 220).rstrip(".")
            gap_plain = _clip(explain.plain(src_g["limits"]), 220).rstrip(".")

            llm_idea = lib.llm.propose_hypothesis(src_m, src_g, m["shared_concepts"], target=target) if getattr(lib, "llm", None) and lib.llm.available() else None
            if llm_idea:
                ensure_cite = lambda txt, tag: txt if re.search(r"\[[MG]\]", txt) else f"{txt.rstrip('.')} {tag}."
                idea_text = ensure_cite(llm_idea["idea"], "[M][G]")
                reasoning = ensure_cite(llm_idea["reasoning"] or f"Bridges {explain.short_name(src_m['title'])} [M] with {explain.short_name(src_g['title'])} [G].", "[M][G]")
                test_plan = ensure_cite(llm_idea["how_to_test"], "[G][M]")
            else:
                idea_text = (
                    f"Combine the mechanism from {explain.short_name(src_m['title'])} ({src_m['section']}) — {method_plain} [M] — "
                    f"to directly address the unsolved limitation in {explain.short_name(src_g['title'])} ({src_g['section']}): {gap_plain} [G]."
                )
                reasoning = (
                    f"Both sections examine {concept} (similarity {m['similarity']:.2f}), yet {explain.short_name(src_g['title'])} "
                    f"leaves this failure mode open [G] while {explain.short_name(src_m['title'])} demonstrates a concrete mechanism [M]."
                )
                test_plan = (
                    f"Reproduce the failure/limit setting from {explain.short_name(src_g['title'])} ({src_g['section']}, p. {src_g['page_start']}) as the baseline [G], "
                    f"apply the method from {explain.short_name(src_m['title'])} ({src_m['section']}, p. {src_m['page_start']}) [M], "
                    f"and measure whether the targeted metric improves without degrading core utility."
                )
            ideas.append(dict(
                title=f"Bridge {explain.short_name(src_m['title'])} ({src_m['section']}) → {explain.short_name(src_g['title'])} ({src_g['section']})",
                idea=idea_text,
                reasoning=reasoning,
                how_to_test=test_plan,
                method_source=(src_m["doc"], src_m["section"], src_m["page_start"]),
                gap_source=(src_g["doc"], src_g["section"], src_g["page_start"]),
            ))
            if len(ideas) >= max_ideas:
                break

    if user_notes and len(ideas) < max_ideas and matches:
        note_row = user_notes[0]
        m = matches[0]
        ideas.append(dict(
            title=f"Incorporate your lab note with {explain.short_name(m['a']['title'])}",
            idea=f"Test your own observation (“{note_row['text'][:200].strip()}” [N]) as an added constraint or objective inside {explain.short_name(m['a']['title'])} ({m['a']['section']}) [A].",
            reasoning="Bridges your team's internal findings directly with the strongest matching section in the library.",
            how_to_test=f"Compare baseline {explain.short_name(m['a']['title'])} against a variant incorporating your note's condition on the same benchmark [A][N].",
            method_source=(m["a"]["doc"], m["a"]["section"], m["a"]["page_start"]),
            gap_source=("", "Your note", 0),
        ))
    return ideas


def _format_matches_and_ideas(lib, target, matches, user_notes, sources=None, source_idx=None):
    """Shared formatter turning matched pairs into cited evaluations, candidate ideas, and source list."""
    sources = [] if sources is None else sources
    source_idx = {} if source_idx is None else source_idx

    def cite_section(sec):
        key = (sec["doc"], sec["section"], sec["page_start"])
        if key not in source_idx:
            sources.append(dict(
                doc=sec["doc"],
                title=sec["title"],
                domain=sec["domain"],
                section=sec["section"],
                page=sec["page_start"],
                page_end=sec["page_end"],
                year=sec.get("published_year"),
                source_type=sec.get("source_type", "paper"),
                kind="section",
                text=sec["plain_summary"],
            ))
            source_idx[key] = len(sources)
        return source_idx[key]

    def cite_note(note_row):
        key = ("note", note_row["id"])
        if key not in source_idx:
            sources.append(dict(
                doc="",
                title="your own note",
                domain=None,
                section="Your note",
                page=0,
                page_end=0,
                year=None,
                source_type="note",
                kind="note",
                text=note_row["text"],
            ))
            source_idx[key] = len(sources)
        return source_idx[key]

    evaluations, formatted_matches = [], []
    for m in matches:
        ia = cite_section(m["a"])
        ib = cite_section(m["b"])
        ev = evaluate_match(lib, m)
        sub = lambda s: s.replace("[A]", f"[{ia}]").replace("[B]", f"[{ib}]")
        ev_cited = dict(
            relation=ev["relation"],
            relation_probs=ev["relation_probs"],
            agreements=[sub(x) for x in ev["agreements"]],
            disagreements=[sub(x) for x in ev["disagreements"]],
            stronger_evidence=sub(ev["stronger_evidence"]),
            uncovered_gaps=[sub(x) for x in ev["uncovered_gaps"]],
        )
        evaluations.append(ev_cited)
        formatted_matches.append(dict(
            similarity=m["similarity"],
            shared_concepts=m["shared_concepts"],
            a=dict(
                cite=ia, doc=m["a"]["doc"], title=m["a"]["title"], section=m["a"]["section"],
                pages=f"{m['a']['page_start']}" + (f"-{m['a']['page_end']}" if m["a"]["page_end"] != m["a"]["page_start"] else ""),
                year=m["a"].get("published_year"), source_type=m["a"].get("source_type", "paper"),
                evidence_score=m["a"]["evidence_score"],
                plain_summary=m["a"]["plain_summary"],
                diagrams=m["a"]["diagrams"],
            ),
            b=dict(
                cite=ib, doc=m["b"]["doc"], title=m["b"]["title"], section=m["b"]["section"],
                pages=f"{m['b']['page_start']}" + (f"-{m['b']['page_end']}" if m["b"]["page_end"] != m["b"]["page_start"] else ""),
                year=m["b"].get("published_year"), source_type=m["b"].get("source_type", "paper"),
                evidence_score=m["b"]["evidence_score"],
                plain_summary=m["b"]["plain_summary"],
                diagrams=m["b"]["diagrams"],
            ),
            evaluation=ev_cited,
        ))

    raw_ideas = synthesize_hypotheses(lib, target, matches, evaluations, user_notes)
    hypotheses = []
    for idea in raw_ideas:
        ms = idea["method_source"]
        gs = idea["gap_source"]
        im = source_idx.get(ms) or next((source_idx[k] for k in source_idx if k[0] == ms[0]), 1)
        if gs[0] == "":
            ig = cite_note(user_notes[0]) if user_notes else im
        else:
            ig = source_idx.get(gs) or next((source_idx[k] for k in source_idx if k[0] == gs[0]), 1)
        sub_idea = lambda s: s.replace("[M]", f"[{im}]").replace("[G]", f"[{ig}]").replace("[A]", f"[{im}]").replace("[N]", f"[{ig}]")
        hypotheses.append(dict(
            title=idea["title"],
            idea=sub_idea(idea["idea"]),
            reasoning=sub_idea(idea["reasoning"]),
            how_to_test=sub_idea(idea["how_to_test"]),
        ))
    return formatted_matches, hypotheses, sources, cite_section


def run_deep_research(lib, target=None, limit=8, top_pairs=5, docs=None):
    """Run all 5 steps of deep cross-document research and return a structured, cited report."""
    papers, notes, matches = match_sections(lib, target=target, limit=limit, top_pairs=top_pairs, docs=docs)
    user_notes = lib.rows("select id, doc, page, section, text from items where kind='note' order by id desc limit 4")
    formatted_matches, hypotheses, sources, _ = _format_matches_and_ideas(lib, target, matches, user_notes)

    section_cards = [
        dict(
            doc=n["doc"],
            title=n["title"],
            section=n["section"],
            pages=f"{n['page_start']}" + (f"-{n['page_end']}" if n["page_end"] != n["page_start"] else ""),
            claims=n["claims"],
            methods=n["methods"],
            results=n["results"],
            limits=n["limits"],
            evidence_score=n["evidence_score"],
            diagrams=n["diagrams"],
            plain_summary=n["plain_summary"],
        )
        for n in notes[:16]
    ]

    return dict(
        scope=target or "library",
        papers=papers,
        sections_studied=len(notes),
        section_notes=section_cards,
        matches=formatted_matches,
        hypotheses=hypotheses,
        sources=sources,
        disclaimer="Candidate ideas are generated from gaps across your current library and should be verified by your research team.",
    )


def sector_timeline(lib, sector, limit=12, docs=None):
    """Compare how a sector evolved from Origin -> Modern Today -> Feasible Future across library & live updates."""
    if docs:
        marks = ",".join("?" * len(docs))
        picked = lib.rows(f"select id, title, domain from docs where id in ({marks})", *docs)
    else:
        picked = lib._pick_papers(sector, limit=limit)
    doc_ids = [p["id"] for p in picked]
    if not doc_ids:
        return dict(
            sector=sector, papers=[], year_span="n/a", origin=[], modern=[],
            evolution=[], future=[], sources=[],
            disclaimer="No papers or live news found for this sector yet.",
        )

    marks = ",".join("?" * len(doc_ids))
    meta_rows = {
        r["id"]: r
        for r in lib.rows(
            f"select id, title, domain, published_year, published_at, coalesce(source_type, 'paper') source_type, added "
            f"from docs where id in ({marks})",
            *doc_ids,
        )
    }
    for d in doc_ids:
        study_sections(lib, doc=d)
    notes = _load_section_notes(lib, doc_ids)
    q_terms = {w.lower() for w in CONCEPT_RE.findall(sector) if w.lower() not in STOP_WORDS}
    by_doc = {}
    for n in notes:
        kw = set(n["keywords"]) | {w.lower() for w in CONCEPT_RE.findall(n["section"])}
        rel = len(q_terms & kw) / max(1, len(q_terms))
        score = rel + 0.35 * n["evidence_score"] + 0.15 * bool(n["methods"])
        by_doc.setdefault(n["doc"], []).append((score, n))

    ordered_docs = sorted(
        meta_rows.values(),
        key=lambda d: (d["published_year"] or 9999, d["source_type"] == "live_news", d["added"] or 0.0),
    )
    years = [d["published_year"] for d in ordered_docs if d["published_year"]]
    year_span = f"{min(years)}–{max(years)}" if years else "undated"

    split = max(1, len(ordered_docs) // 2) if len(ordered_docs) > 1 else 1
    origin_docs = ordered_docs[:min(4, split)]
    modern_docs = ordered_docs[split:][-5:] if len(ordered_docs) > 1 else []
    # Also ensure any live_paper / live_news docs are visible in modern_docs
    modern_ids = {d["id"] for d in modern_docs}
    for d in ordered_docs:
        if d["source_type"] in ("live_paper", "live_news") and d["id"] not in modern_ids and d not in origin_docs:
            modern_docs.append(d)
            modern_ids.add(d["id"])

    # Match sections across eras (Origin vs Modern)
    origin_secs = [sec for d in origin_docs for _, sec in sorted(by_doc.get(d["id"], []), key=lambda x: -x[0])[:3]]
    modern_secs = [sec for d in modern_docs for _, sec in sorted(by_doc.get(d["id"], []), key=lambda x: -x[0])[:3]]
    era_candidates = []
    for a in origin_secs:
        for b in modern_secs:
            if a["doc"] == b["doc"]:
                continue
            sim, shared = _section_pair_similarity(a, b)
            era_candidates.append((sim + 0.15 * len(shared), sim, shared, a, b))
    era_candidates.sort(key=lambda x: -x[0])
    era_matches, seen_doc_pairs = [], set()
    for _, sim, shared, a, b in era_candidates:
        dp = (a["doc"], b["doc"])
        if dp in seen_doc_pairs:
            continue
        seen_doc_pairs.add(dp)
        era_matches.append(dict(similarity=sim, shared_concepts=shared[:8], a=a, b=b))
        if len(era_matches) >= 4:
            break

    sources, source_idx = [], {}
    user_notes = lib.rows("select id, doc, page, section, text from items where kind='note' order by id desc limit 4")
    evolution, future, sources, cite_section = _format_matches_and_ideas(
        lib, sector, era_matches, user_notes, sources=sources, source_idx=source_idx
    )

    def summarize_bucket(doc_list):
        out = []
        for d in doc_list:
            cand = sorted(by_doc.get(d["id"], []), key=lambda x: -x[0])
            if not cand:
                continue
            sec = cand[0][1]
            idx = cite_section(sec)
            out.append(dict(
                cite=idx,
                doc=d["id"],
                title=d["title"],
                section=sec["section"],
                year=d["published_year"] or "n/a",
                source_type=d["source_type"],
                summary=_clip(sec["plain_summary"] or sec["methods"] or sec["claims"], 220),
                limits=_clip(sec["limits"], 180) if sec["limits"] else "",
            ))
        return out

    return dict(
        sector=sector,
        papers=ordered_docs,
        year_span=year_span,
        origin=summarize_bucket(origin_docs),
        modern=summarize_bucket(modern_docs),
        evolution=evolution,
        future=future,
        sources=sources,
        disclaimer="Evolution compares earliest vs newest sources in your library; candidate future steps should be verified by your team.",
    )
