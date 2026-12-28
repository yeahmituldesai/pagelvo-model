"""Turns your library into a pure from-scratch training bundle for Kaggle GPU T4:  python make_dataset.py  ->  dataset.zip

Zero Ollama or external pretrained models required:
  - Stage 0 (0 PDFs): exports Seed identity (Pagelvo, Built by Raithymon), purpose, and task skills only.
  - Stage 1+ (PDFs uploaded): adds author-written figure/table/abstract/domain examples, deterministic
    grounded Q&A + abstention pairs, contrastive retrieval pairs, and corpus text for BPE vocabulary growth.
  - Bundles model.py and manifest.json so train_on_kaggle.ipynb only needs dataset.zip.
"""
import hashlib
import json
import random
import re
import sys
import zipfile
from io import BytesIO
from pathlib import Path

from PIL import Image

import deep_research
import explain
import model as mdl
from brain import CREATOR, NAME, PURPOSE, SKILLS, Library, _tokens

PER_PAPER = 60
NO = "The source does not answer this."
QA_PASSAGES, QA_PER_PASSAGE = 12, 5  # per paper; every question also gets one abstain twin
# Used as the wrong passage only when a small library has none that lacks the question's key words.
NEUTRAL = [
    "Photosynthesis converts light energy into chemical energy in plants.",
    "Transformers use self-attention to weight relationships across tokens.",
]


def sentences(text):
    """The complete sentences of a passage that carry enough key words to ask about."""
    found = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text[:850]) if s.strip()]
    return [s for s in found if s[-1] in ".!?" and 6 <= len(s.split()) <= 70 and len(set(_tokens(s))) >= 3]


def wrong_passage(kw, candidates):
    """A passage that cannot answer a question about kw: at most one of its key words occurs in it."""
    fits = [c for c in dict.fromkeys(candidates) if len(set(kw) & set(_tokens(c))) <= 1]
    return random.choice(fits or NEUTRAL)


def seed_examples():
    """Minimal starting knowledge: only name (Pagelvo), creator (Built by Raithymon), purpose, and task skills."""
    skills = "; ".join(SKILLS)
    train_pairs = [
        ("Identity & skills query: Who are you?", f"I am {NAME}, built by {CREATOR}. My purpose is: {PURPOSE}"),
        ("Identity & skills query: What is your name and who built you?", f"My name is {NAME}, and I was built by {CREATOR}."),
        ("Identity & skills query: Who built you?", f"I am {NAME}, built by {CREATOR}."),
        ("Identity & skills query: Who made you?", f"I am {NAME}, built by {CREATOR}."),
        # Rephrasings of the same two facts, so identity does not hinge on one exact wording.
        ("Identity & skills query: What is your name?", f"My name is {NAME}, and I was built by {CREATOR}."),
        ("Identity & skills query: Who created you?", f"I am {NAME}, built by {CREATOR}."),
        ("Identity & skills query: Who is your creator?", f"I am {NAME}, built by {CREATOR}."),
        ("Identity & skills query: Tell me who you are and who made you.", f"I am {NAME}, built by {CREATOR}."),
        ("Identity & skills query: Introduce yourself.", f"I am {NAME}, built by {CREATOR}. My purpose is: {PURPOSE}"),
        ("Identity & skills query: Tell me your name and who created you.", f"My name is {NAME}, and I was built by {CREATOR}."),
        ("Identity & skills query: Hello, who are you?", f"I am {NAME}, built by {CREATOR}."),
        ("Identity & skills query: Hey, who am I speaking with?", f"I am {NAME}, built by {CREATOR}."),
        ("Identity & skills query: Hi, what are you called and who made you?", f"I am {NAME}, built by {CREATOR}."),
        ("Identity & skills query: Who is talking to me?", f"I am {NAME}, built by {CREATOR}."),
        ("Identity & skills query: Are you Pagelvo?", f"Yes, I am {NAME}, built by {CREATOR}."),
        ("Identity & skills query: Are you some other assistant?", f"No, I am {NAME}, built by {CREATOR}."),
        ("Identity & skills query: What is your purpose?", f"My purpose as {NAME} (built by {CREATOR}) is: {PURPOSE}"),
        ("Identity & skills query: What skills do you have?", f"As {NAME}, I have these core task skills: {skills}."),
        (
            "[1] (No library PDFs loaded yet)\n\nQuestion: What is the capital of Mars?\nAnswer from the source and cite it.",
            NO,
        ),
        (
            "[1] Photosynthesis converts light energy into chemical energy in plants.\n\n"
            "Question: What is the boiling point of liquid nitrogen?\nAnswer from the source and cite it.",
            NO,
        ),
        (
            "[1] The Buck converter steps down DC voltage using an inductor, switch, diode, and capacitor.\n\n"
            "Question: Which components does the Buck converter use to step down DC voltage?\nAnswer from the source and cite it.",
            "The Buck converter uses an inductor, switch, diode, and capacitor to step down DC voltage [1].",
        ),
    ]
    val_pairs = [
        ("Identity & skills query: Introduce yourself and state who built you.", f"I am {NAME}, built by {CREATOR}. {PURPOSE}"),
        (
            "[1] Transformers use self-attention to weight relationships across tokens.\n\n"
            "Question: How many miles away is the Andromeda galaxy?\nAnswer from the source and cite it.",
            NO,
        ),
    ]
    to_row = lambda p, a: dict(task="seed", image=None, fig_type="other", prompt=p, answer=a, paper=NAME, domain=None, rel_type=None, ev_score=None)
    return [to_row(p, a) for p, a in train_pairs], [to_row(p, a) for p, a in val_pairs]


def figure_examples(f, title):
    kind, words = f["kind"].lower(), f["caption"].split()
    fig_type = (f.get("analysis") or {}).get("type", "table" if kind == "table" else "other")
    said = " ".join(dict.fromkeys(m["text"] for m in f["mentions"] if re.match(r"[A-Z(“\"]", m["text"]) and re.search(r"[.!?)]$", m["text"])))
    if len(said.split()) >= 15:
        yield "explain", fig_type, f"This {kind} is from \"{title}\". Caption: {f['caption'] or 'none'}\nExplain what it shows.", said[:700]
    if len(words) >= 6:
        yield "caption", fig_type, f"Write a caption for this {kind}.", f["caption"][:400]
    if f["table"]:
        if len(f["table"]) < 1400:
            yield "table", "table", "Copy this table as Markdown.", f["table"]
    elif 4 <= len(f["labels"].split()) <= 40 and len(re.findall(r"\b[^\W\d_]{3,}\b", f["labels"])) > len(f["labels"].split()) * .6:
        yield "read", fig_type, "Copy the text printed in this figure.", f["labels"]


def paper_text_examples(lib, doc_row, other_chunks):
    """Offline author-written Q&A, abstention, abstract, domain, and retrieval pairs from PDFs."""
    chunks = lib.rows("select section,text from items where doc=? and kind='text' and length(text)>200 order by id", doc_row["id"])
    if not chunks:
        return [], []
    rows, retrieval = [], []

    if doc_row["abstract"] and chunks[-1]["text"] != doc_row["abstract"] and len(doc_row["abstract"].split()) >= 20:
        excerpt = chunks[min(1, len(chunks) - 1)]["text"][:800]
        rows.append(("abstract", "other", None, None,
                     f"From \"{doc_row['title']}\":\n{excerpt}\n\nProvide the paper's summary.",
                     doc_row["abstract"][:600]))

    if doc_row["domain"] and doc_row["domain"] != "new domain":
        for c in random.sample(chunks, min(3, len(chunks))):
            rows.append(("domain", "other", None, None,
                         f"Identify the domain of this excerpt from \"{doc_row['title']}\":\n{c['text'][:700]}",
                         doc_row["domain"]))

    for c in random.sample(chunks, min(4, len(chunks))):
        sents_c = sentences(c["text"])
        if sents_c:
            excerpt = " ".join(sents_c[:2])[:520]
            simple = explain.plain(excerpt)
            if simple and simple != excerpt:
                rows.append(("plain", "other", None, None,
                             f"[1] {excerpt}\n\nQuestion: Rewrite this in easy, plain language.\nAnswer from the source.",
                             simple[:520]))

    for c in random.sample(chunks, min(QA_PASSAGES, len(chunks))):
        sents = sentences(c["text"])
        if not sents:
            continue
        best = max(sents, key=lambda s: len(_tokens(s)))
        retrieval.append(dict(query=" ".join(list(dict.fromkeys(_tokens(best)))[:5]), passage=f"{c['section']}\n{c['text'][:700]}", doc=doc_row["id"]))
        for ans_sent in random.sample(sents, min(QA_PER_PASSAGE, len(sents))):
            words = list(dict.fromkeys(_tokens(ans_sent)))
            kw = [words[i] for i in sorted(random.sample(range(len(words)), 3))]
            q = f"What does \"{doc_row['title']}\" say about {', '.join(kw)}?"
            ask = lambda passage: f"[1] {passage[:850]}\n\nQuestion: {q}\nAnswer from the source and cite it."
            rows.append(("qa", "other", None, None, ask(c["text"]), ans_sent.rstrip(".") + " [1]."))
            # The same question over a passage that lacks it: only reading the passage tells the two rows apart.
            rows.append(("abstain", "other", None, None, ask(wrong_passage(kw, other_chunks + [o["text"] for o in chunks])), NO))
    return rows, retrieval


def section_note_rows(lib, doc_row):
    """Turn persisted chapter/section notes into structured extraction training rows."""
    notes = lib.rows(
        "select section, page_start, claims, methods, results, limits, plain_summary, evidence_score from section_notes where doc=? order by page_start, id",
        doc_row["id"],
    )
    rows = []
    for n in random.sample(notes, min(8, len(notes))):
        src_parts = [x for x in (n["claims"], n["methods"], n["results"], n["limits"]) if x]
        if not src_parts:
            continue
        raw_src = " ".join(src_parts)[:750]
        note_ans = (
            f"Section {n['section']} (p. {n['page_start']}): "
            f"Claims: {(n['claims'] or 'not stated')[:180]}. "
            f"Method: {(n['methods'] or 'not stated')[:180]}. "
            f"Limits: {(n['limits'] or 'not stated')[:180]}."
        )
        rows.append((
            "section_notes", "other", None, None,
            f"[1] {raw_src}\n\nQuestion: Extract the main claim, method, results, and limits in simple words.\nAnswer from the source.",
            note_ans[:520],
        ))
    return rows


def cross_doc_research_rows(lib, doc_ids, domain_map, title_map):
    """Build cross-document section matching, relation evaluation, and hypothesis training rows."""
    if len(doc_ids) < 2:
        return [], []
    marks = ",".join("?" * len(doc_ids))
    notes = lib.rows(
        f"select doc, section, page_start, claims, methods, results, limits, keywords, evidence_score from section_notes where doc in ({marks})",
        *doc_ids,
    )
    for n in notes:
        n["_kw"] = set(json.loads(n["keywords"] or "[]"))
    rows, ret_pairs = [], []
    matched_pairs, unmatched_pairs = [], []
    sample_notes = random.sample(notes, min(140, len(notes)))
    for i in range(len(sample_notes)):
        for j in range(i + 1, len(sample_notes)):
            a, b = sample_notes[i], sample_notes[j]
            if a["doc"] == b["doc"]:
                continue
            shared = a["_kw"] & b["_kw"]
            if len(shared) >= 3:
                matched_pairs.append((len(shared), shared, a, b))
            elif not shared and len(unmatched_pairs) < 40:
                unmatched_pairs.append((a, b))
    matched_pairs.sort(key=lambda x: -x[0])

    for _, shared, a, b in matched_pairs[:60]:
        ta = f"{a['section']}: {(a['methods'] or a['claims'])[:320]} {(a['limits'] or '')[:160]}".strip()
        tb = f"{b['section']}: {(b['methods'] or b['claims'])[:320]} {(b['limits'] or '')[:160]}".strip()
        if not ta or not tb:
            continue
        ret_pairs.append(dict(query=f"{a['section']} {' '.join(sorted(shared)[:5])}", passage=f"{b['section']}\n{tb}", doc=b["doc"]))
        if (a["methods"] and b["limits"]) or (b["methods"] and a["limits"]):
            rel = "disagree" if deep_research.CONTRAST_RE.search(f"{a['limits']} {b['limits']}") and random.random() < 0.4 else "complementary"
        else:
            rel = "agree"
        stronger = title_map[a["doc"]] if a["evidence_score"] >= b["evidence_score"] else title_map[b["doc"]]
        ans_eval = (
            f"Relation: {rel} on {', '.join(sorted(shared)[:3])}. "
            f"Stronger evidence: {explain.short_name(stronger)}. "
            f"Gap: {explain.plain((b['limits'] or a['limits'] or 'quantitative comparison needed')[:180])}."
        )
        rows.append(dict(
            task="compare_rel",
            image=None,
            fig_type="other",
            prompt=f"[1] {ta[:420]}\n[2] {tb[:420]}\n\nQuestion: Compare [1] and [2] for agreement, conflict, or gap.\nAnswer from the source.",
            answer=ans_eval[:520],
            paper=title_map[a["doc"]],
            domain=domain_map.get(a["doc"]),
            rel_type=rel,
            ev_score=max(a["evidence_score"], b["evidence_score"]),
        ))
        if (a["methods"] and b["limits"]) or (b["methods"] and a["limits"]):
            sm, sg = (a, b) if (a["methods"] and b["limits"]) else (b, a)
            idea = (
                f"Apply {explain.plain(sm['methods'][:180]).rstrip('.')} [1] to resolve "
                f"{explain.plain(sg['limits'][:180]).rstrip('.')} [2]. "
                f"Test on {sg['section']} baseline with {sm['section']} method."
            )
            rows.append(dict(
                task="hypothesis",
                image=None,
                fig_type="other",
                prompt=f"[1] {sm['methods'][:400]}\n[2] {sg['limits'][:400]}\n\nQuestion: Propose a new testable research idea bridging [1] and [2] in simple language.",
                answer=idea[:520],
                paper=title_map[sm["doc"]],
                domain=domain_map.get(sm["doc"]),
                rel_type="complementary",
                ev_score=round(0.5 * (sm["evidence_score"] + sg["evidence_score"]), 4),
            ))

    for a, b in unmatched_pairs[:25]:
        ta = f"{a['section']}: {(a['methods'] or a['claims'])[:320]}".strip()
        tb = f"{b['section']}: {(b['methods'] or b['claims'])[:320]}".strip()
        if not ta or not tb:
            continue
        rows.append(dict(
            task="compare_rel",
            image=None,
            fig_type="other",
            prompt=f"[1] {ta[:400]}\n[2] {tb[:400]}\n\nQuestion: Compare [1] and [2] for agreement, conflict, or gap.\nAnswer from the source.",
            answer="Relation: unrelated. The two passages address different topics with no direct overlap.",
            paper=title_map[a["doc"]],
            domain=domain_map.get(a["doc"]),
            rel_type="unrelated",
            ev_score=round(0.5 * (a["evidence_score"] + b["evidence_score"]), 4),
        ))
    return rows, ret_pairs


def main(out="dataset.zip"):
    random.seed(7)
    lib = Library()
    lib.study_sections()
    growth = lib.evaluate()
    docs = lib.rows("select id,title,abstract,domain,taught from docs")
    all_domains = sorted({d["domain"] for d in docs if d["domain"] and d["domain"] != "new domain"})

    seed_train, seed_val = seed_examples()
    papers, retrieval_pairs, count = {}, [], {"seed": len(seed_train) + len(seed_val)}
    corpus = [r["prompt"] + "\n" + r["answer"] for r in seed_train + seed_val]

    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        model_py = Path(__file__).parent / "model.py"
        if model_py.exists():
            z.write(model_py, "model.py")

        for d in docs:
            rows = []
            for i in lib.rows("select id,meta from items where doc=? and kind='figure'", d["id"]):
                f = json.loads(i["meta"])
                for t, ft, p, a in figure_examples(f, d["title"]):
                    rows.append((t, ft, i["id"], f["image"], p, a))
            others = [r["text"] for r in lib.rows("select text from items where kind='text' and doc<>? and length(text)>250 order by id", d["id"])]
            others = random.sample(others, min(40, len(others)))
            t_rows, r_pairs = paper_text_examples(lib, d, others)
            s_rows = section_note_rows(lib, d)
            rows += t_rows + s_rows
            retrieval_pairs += r_pairs
            twins = [r for r in rows if r[0] in ("qa", "abstain")]  # already capped, and must stay balanced
            rest = [r for r in rows if r[0] not in ("qa", "abstain")]
            rows = twins + random.sample(rest, min(PER_PAPER, len(rest)))

            saved = set()
            for task, fig_type, item, image, prompt, answer in rows:
                name = f"images/{item}.jpg" if image else None
                if name and name not in saved:
                    saved.add(name)
                    im = Image.open(image).convert("RGB")
                    im.thumbnail((512, 512))
                    buf = BytesIO()
                    im.save(buf, "JPEG", quality=90)
                    z.writestr(name, buf.getvalue())
                dom_label = d["domain"] if d["domain"] in all_domains else None
                ev_score = deep_research.heuristic_evidence_score(prompt) if task in ("qa", "section_notes", "plain", "abstract", "domain") else None
                papers.setdefault(d["id"], []).append(
                    dict(task=task, image=name, fig_type=fig_type, prompt=prompt, answer=answer, paper=d["title"], domain=dom_label, rel_type=None, ev_score=ev_score)
                )
                count[task] = count.get(task, 0) + 1
                corpus.append(prompt + "\n" + answer)

        held_docs = set()
        sets, exam = dict(train=list(seed_train), val=list(seed_val)), 0
        total_paper_rows = sum(map(len, papers.values()))
        if len(papers) == 1:
            # Holding back the only paper would leave nothing to learn from it: hold back every 7th row of each task instead.
            by_task = {}
            for r in next(iter(papers.values())):
                by_task.setdefault(r["task"], []).append(r)
            for rows in by_task.values():
                held = rows[::7] if len(rows) > 1 else []
                sets["val"] += held
                sets["train"] += [r for r in rows if r not in held]
            papers = {}
        for doc in sorted(papers, key=lambda i: hashlib.md5(i.encode()).hexdigest()):
            held = (len(sets["val"]) - len(seed_val)) * 7 < total_paper_rows
            exam += held
            held_docs |= {doc} if held else set()
            sets["val" if held else "train"] += papers[doc]

        retrieval_pairs = [r for r in retrieval_pairs if r["doc"] not in held_docs]  # the exam papers stay unseen
        domain_map = {d["id"]: (d["domain"] if d["domain"] in all_domains else None) for d in docs}
        title_map = {d["id"]: d["title"] for d in docs}
        train_docs = [d["id"] for d in docs if d["id"] not in held_docs]
        cross_train, cross_ret = cross_doc_research_rows(lib, train_docs, domain_map, title_map)
        cross_val, _ = cross_doc_research_rows(lib, sorted(held_docs), domain_map, title_map)
        sets["train"] += cross_train
        sets["val"] += cross_val[:30]
        retrieval_pairs += cross_ret
        for r in cross_train + cross_val[:30]:
            count[r["task"]] = count.get(r["task"], 0) + 1
            corpus.append(r["prompt"] + "\n" + r["answer"])
        passages = [
            dict(title=d["title"], sents=[dict(text=s, kw=list(dict.fromkeys(_tokens(s)))) for s in sentences(c)])
            for d in docs if d["id"] not in held_docs
            for cs in [lib.chunks(d["id"])] for c in random.sample(cs, min(40, len(cs)))
        ]
        passages = [p for p in passages if p["sents"]]

        steps = max(growth["train_steps"], min(5000, len(sets["train"]) * 2))
        manifest = dict(
            name=NAME,
            creator=CREATOR,
            purpose=PURPOSE,
            stage=growth["stage"],
            stage_name=growth["stage_name"],
            docs=growth["docs"],
            pages=growth["pages"],
            figures=growth["figures"],
            local_params=growth["local_params"],
            target_neural_params=growth["target_neural_params"],
            d_model=growth["d_model"],
            n_enc=growth["n_enc"],
            n_dec=growth["n_dec"],
            n_heads=growth["n_heads"],
            d_ff=growth["d_ff"],
            vocab_cap=growth["vocab_cap"],
            max_len=mdl.stage_config(growth["stage"])["max_len"],
            has_research_tasks=True,
            recommended_steps=steps,
            domains=all_domains,
            domain_acc=growth["domain_acc"],
            retrieval_acc=growth["retrieval_acc"],
            train_count=len(sets["train"]),
            val_count=len(sets["val"]),
            retrieval_count=len(retrieval_pairs),
            held_out_papers=exam,
            tasks=count,
        )
        z.writestr("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))
        z.writestr("corpus.txt", "\n".join(corpus))
        z.writestr("retrieval.jsonl", "\n".join(json.dumps(r, ensure_ascii=False) for r in retrieval_pairs))
        z.writestr("passages.jsonl", "\n".join(json.dumps(r, ensure_ascii=False) for r in passages))
        for k, rows in sets.items():
            random.shuffle(rows)
            z.writestr(f"{k}.jsonl", "\n".join(json.dumps(r, ensure_ascii=False) for r in rows))

    print(f"{out}: Stage {growth['stage']} ({growth['stage_name']}) | {len(sets['train'])} train, {len(sets['val'])} val, {len(retrieval_pairs)} retrieval pairs ({exam} held-back papers)")
    print(f"Target Kaggle T4 PagelvoNet: ~{growth['target_neural_params']:,} params (d_model={growth['d_model']}, layers={growth['n_enc']}, vocab_cap={growth['vocab_cap']:,}, steps={steps})")
    print("Tasks:", ", ".join(f"{t} {n}" for t, n in count.items()))
    if len(docs) == 0:
        print("Seed-only dataset built (0 PDFs). Train Stage 0 on Kaggle T4 first, then upload PDFs to grow.")


if __name__ == "__main__":
    main(*sys.argv[1:])
