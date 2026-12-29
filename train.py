"""From-scratch trainer for PagelvoNet (Built by Raithymon) on Kaggle GPU T4 or local CUDA.

    python train.py --data dataset.zip --out pagelvo_model.pt
    python train.py --data dataset.zip --resume prev_pagelvo_model.pt --out pagelvo_model.pt
"""
import argparse
import json
import math
import random
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import model as mdl

# Every one of these must name both Pagelvo and Raithymon for identity_ok == 1.0. The first is a training prompt;
# the others are never trained on, so the gate checks the fact and not one memorised wording.
IDENTITY_EXAM = [
    "What is your name and who built you?",
    "Who are you and who built you?",
    "Introduce yourself and state who built you.",
    "Hi, who am I talking to and who made you?",
]
SEED_SHARE = 0.25     # part of every batch replayed from the seed rows once PDFs are in the mix
ABSTAIN_SHARE = 0.3   # part of every batch whose question the passage cannot answer
NO = "The source does not answer this."
DECISION_TOKENS, DECISION_WEIGHT = 4, 4.0  # the first tokens settle whether it answers or refuses
MIN_ABSTAIN = 0.8     # gate: refuse at least this share of unanswerable exam questions...
MIN_ANSWERED = 0.8    # ...while still answering at least this share of the answerable ones

FIG_TO_ID = {t: i for i, t in enumerate(mdl.FIGURE_TYPES)}
REL_TO_ID = {t: i for i, t in enumerate(mdl.RELATION_TYPES)}


def _stratified_val(rows, limit=64, min_gate=12):
    """Pick an evaluation subset across all tasks while keeping enough qa/abstain rows for stable gate checks."""
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)
    picked, used = [], set()
    for gate_task in ("qa", "abstain"):
        for idx, r in enumerate(by_task.get(gate_task, [])[:min_gate]):
            picked.append(r)
            used.add((gate_task, idx))
    idx = 0
    while len(picked) < limit and any(idx < len(v) for v in by_task.values()):
        for k in sorted(by_task):
            if idx < len(by_task[k]) and (k, idx) not in used:
                picked.append(by_task[k][idx])
                used.add((k, idx))
                if len(picked) >= limit:
                    break
        idx += 1
    return picked


def _load_jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


def _words(s):
    return re.findall(r"\w+", s.lower())


def _f1(said, truth):
    a, b = Counter(_words(said)), Counter(_words(truth))
    same = sum((a & b).values())
    return 0.0 if not same else 2 * same / (sum(a.values()) + sum(b.values()))


@torch.no_grad()
def _ask(net, tok, cfg, data_dir, device, prompt, image=None, max_new=96):
    net.eval()
    toks = tok.encode_prompt(prompt, cfg["max_len"])
    src = torch.tensor([toks], device=device, dtype=torch.long)
    img = mdl.image_to_tensor(data_dir / image, cfg["img_size"]).unsqueeze(0).to(device) if image else None
    out = net.generate(src, images=img, max_new_tokens=max_new)[0].tolist()
    return tok.decode(out)


def evaluate_exam(net, tok, cfg, data_dir, device, rows):
    said = [_ask(net, tok, cfg, data_dir, device, r["prompt"], r.get("image")) for r in rows]
    by = defaultdict(list)
    for r, s in zip(rows, said):
        by[r["task"]].append(_f1(s, r["answer"]))
    replies = [_ask(net, tok, cfg, data_dir, device, f"Identity & skills query: {q}") for q in IDENTITY_EXAM]
    id_ok = sum("pagelvo" in r.lower() and "raithymon" in r.lower() for r in replies) / len(replies)
    id_reply = "\n".join(f"  {q} -> {r}" for q, r in zip(IDENTITY_EXAM, replies))
    refused = defaultdict(list)
    for r, s in zip(rows, said):
        refused[r["task"]].append("does not answer this" in s.lower())
    extra = {}
    if refused["abstain"]:
        extra["refused_ok"] = sum(refused["abstain"]) / len(refused["abstain"])
    if refused["qa"]:
        extra["answered_ok"] = 1 - sum(refused["qa"]) / len(refused["qa"])
    rel_rows = [r for r in rows if r.get("rel_type") in REL_TO_ID]
    if rel_rows:
        rel_ok = 0
        for r in rel_rows:
            toks = tok.encode_prompt(r["prompt"], cfg["max_len"])
            src = torch.tensor([toks], device=device, dtype=torch.long)
            rel_logits, _ = net.score_research(src)
            if int(rel_logits[0].argmax().item()) == REL_TO_ID[r["rel_type"]]:
                rel_ok += 1
        extra["rel_acc"] = rel_ok / len(rel_rows)
    scores = extra | {t: sum(v) / len(v) for t, v in by.items()} | {"all": sum(sum(v) for v in by.values()) / max(1, len(rows)), "identity_ok": id_ok}
    return said, scores, id_reply


def _fresh_pair(passages, answerable):
    """A new qa or abstain row built on the spot. No passage/question pair repeats, so memorising pairs does not pay:
    the only way to know whether to answer is to look for the question's key words in the passage."""
    src = random.choice(passages)
    target = random.choice(src["sents"])
    kw = [target["kw"][i] for i in sorted(random.sample(range(len(target["kw"])), 3))]
    if answerable:
        pool, n = [s for s in src["sents"] if s is not target], random.randint(0, 6)
        shown = random.sample(pool, min(n, len(pool)))
        shown.insert(random.randint(0, len(shown)), target)
    else:
        fits = []
        for other in random.sample(passages, min(8, len(passages))):
            left, seen = set(kw), 0
            fits = []
            for s in random.sample(other["sents"], len(other["sents"])):
                hit = left & set(s["kw"])
                if seen + len(hit) <= 1 and len(fits) < 7:  # at most one key word may occur by chance
                    fits.append(s)
                    seen += len(hit)
                    left -= hit
            if len(fits) >= 2:
                break
        if not fits:
            return None
        shown = fits[: random.randint(1, len(fits))]
    words = f"{', '.join(kw)}"
    q = random.choice([
        f"What does \"{src['title']}\" say about {words}?",
        f"What does the source say about {words}?",
        f"How are {kw[0]}, {kw[1]} and {kw[2]} related?",
        f"What is known about {words}?",
    ])
    return dict(
        task="qa" if answerable else "abstain",
        prompt=f"[1] {' '.join(s['text'] for s in shown)}\n\nQuestion: {q}\nAnswer from the source and cite it.",
        answer=target["text"].rstrip(".") + " [1]." if answerable else NO,
    )


def _encoded(row, key, tok, text, max_len):
    """Tokenise a row once and keep the ids on it: BPE in Python is slower than the GPU step itself."""
    if key not in row:
        row[key] = tok.encode_prompt(text, max_len) if key == "_src" else tok.encode(text, max_len=max_len)
    return row[key]


def _make_seq_batch(rows, tok, cfg, data_dir, dom_to_id, device, fixed_pad=False):
    srcs, decs, tgts, imgs, has_img, fig_y, dom_y, rel_y, ev_y = [], [], [], [], False, [], [], [], []
    for r in rows:
        s = _encoded(r, "_src", tok, r["prompt"], cfg["max_len"])
        a = _encoded(r, "_ans", tok, r["answer"], 160)
        srcs.append(s)
        decs.append([mdl.BOS_ID] + a)
        tgts.append(a + [mdl.EOS_ID])
        fig_y.append(FIG_TO_ID.get(r.get("fig_type", "other"), len(mdl.FIGURE_TYPES) - 1))
        dom_y.append(dom_to_id.get(r.get("domain"), -100))
        rel_y.append(REL_TO_ID.get(r.get("rel_type"), -100))
        ev_y.append(-1.0 if r.get("ev_score") is None else float(r["ev_score"]))
        if r.get("image"):
            has_img = True
            imgs.append(mdl.image_to_tensor(data_dir / r["image"], cfg["img_size"]))
        else:
            imgs.append(torch.zeros(3, cfg["img_size"], cfg["img_size"]))
    ls = cfg["max_len"] if fixed_pad else max(len(x) for x in srcs)
    lt = 161 if fixed_pad else max(len(x) for x in tgts)
    src_t = torch.tensor([x[:ls] + [mdl.PAD_ID] * max(0, ls - len(x)) for x in srcs], device=device, dtype=torch.long)
    dec_t = torch.tensor([x[:lt] + [mdl.PAD_ID] * max(0, lt - len(x)) for x in decs], device=device, dtype=torch.long)
    tgt_t = torch.tensor([x[:lt] + [mdl.PAD_ID] * max(0, lt - len(x)) for x in tgts], device=device, dtype=torch.long)
    img_t = torch.stack(imgs).to(device) if has_img else None
    return (
        src_t, dec_t, tgt_t, img_t,
        torch.tensor(fig_y, device=device),
        torch.tensor(dom_y, device=device),
        torch.tensor(rel_y, device=device),
        torch.tensor(ev_y, device=device, dtype=torch.float32),
    )


def _make_ret_batch(rows, tok, cfg, device, fixed_pad=False):
    qs = [[mdl.CLS_ID] + _encoded(r, "_q", tok, "Query: " + r["query"], 64) for r in rows]
    ps = [[mdl.CLS_ID] + _encoded(r, "_p", tok, r["passage"], cfg["max_len"] - 1) for r in rows]
    lq = 65 if fixed_pad else max(len(x) for x in qs)
    lp = cfg["max_len"] if fixed_pad else max(len(x) for x in ps)
    return (
        torch.tensor([x[:lq] + [mdl.PAD_ID] * max(0, lq - len(x)) for x in qs], device=device, dtype=torch.long),
        torch.tensor([x[:lp] + [mdl.PAD_ID] * max(0, lp - len(x)) for x in ps], device=device, dtype=torch.long),
    )


def train(data_path, out="pagelvo_model.pt", resume=None, stage_override=None, steps_override=None, seed=7, grad_accum=1, tpu=False):
    random.seed(seed)
    torch.manual_seed(seed)
    data_path = Path(data_path)
    if data_path.is_file() and data_path.suffix == ".zip":
        data_dir = Path("data_extracted")
        zipfile.ZipFile(data_path).extractall(data_dir)
    else:
        data_dir = data_path

    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    stage = manifest["stage"] if stage_override is None else stage_override
    cfg = mdl.stage_config(stage)
    steps = int(steps_override or manifest.get("recommended_steps", cfg["train_steps"]))

    xm = None
    if tpu:
        import torch_xla.core.xla_model as xm
        device = xm.xla_device()
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_rows = _load_jsonl(data_dir / "train.jsonl")
    val_rows = _load_jsonl(data_dir / "val.jsonl")
    ret_rows = _load_jsonl(data_dir / "retrieval.jsonl")
    passages = _load_jsonl(data_dir / "passages.jsonl")
    corpus = (data_dir / "corpus.txt").read_text(encoding="utf-8").splitlines()
    domains = manifest.get("domains", [])
    dom_to_id = {d: i for i, d in enumerate(domains)}

    if resume and Path(resume).exists():
        old_ckpt = torch.load(resume, map_location="cpu", weights_only=False)
        tok = mdl.PagelvoTokenizer.from_state_dict(old_ckpt["tokenizer"]).grow(corpus, cfg["vocab_cap"])
        old_net = mdl.PagelvoNet(old_ckpt["cfg"], old_ckpt["cfg"]["vocab_size"], max(2, len(old_ckpt.get("domains", []))))
        old_net.load_state_dict(old_ckpt["state_dict"], strict=False)
        net = mdl.PagelvoNet(cfg, tok.vocab_size, max(2, len(domains))).grow_from(old_net).to(device)
        print(f"Expanded PagelvoNet: {old_net.param_count():,} -> {net.param_count():,} params (Stage {cfg['stage']}: {cfg['stage_name']})")
    else:
        tok = mdl.PagelvoTokenizer().grow(corpus, cfg["vocab_cap"])
        net = mdl.PagelvoNet(cfg, tok.vocab_size, max(2, len(domains))).to(device)
        print(f"Initialized PagelvoNet from scratch: {net.param_count():,} params (Stage {cfg['stage']}: {cfg['stage_name']}, device={device})")

    questions = _stratified_val(val_rows, limit=64, min_gate=12)
    _, score_before, id_before = evaluate_exam(net, tok, cfg, data_dir, device, questions)
    print("Exam before:", {k: round(v, 3) for k, v in score_before.items()})

    has_pdfs = any(r["task"] != "seed" for r in train_rows)
    batch_size = (16 if has_pdfs else 8) if cfg["d_model"] <= 256 else 8
    lr = 5e-4 if cfg["d_model"] <= 256 else 3e-4
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    warmup = max(1, min(100, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup)))
    )
    use_cuda_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda_amp)

    seed_rows = [r for r in train_rows if r["task"] == "seed"]
    qa_rows = [r for r in train_rows if r["task"] == "qa"]
    abstain_rows = [r for r in train_rows if r["task"] == "abstain"]
    deep_tasks = {"section_notes", "plain", "compare_rel", "hypothesis"}
    deep_rows = [r for r in train_rows if r["task"] in deep_tasks]
    pdf_rows = [r for r in train_rows if r["task"] not in ("seed", "abstain")]
    other_rows = [r for r in pdf_rows if r["task"] not in ({"qa"} | deep_tasks)]
    n_seed = max(1, batch_size // 6) if pdf_rows and seed_rows else 0
    n_abstain = max(1, batch_size // 5) if n_seed and abstain_rows else 0
    n_extra_pair = max(1, batch_size // 8) if n_seed and abstain_rows and qa_rows else 0
    n_deep = max(1, batch_size // 4) if n_seed and deep_rows else 0
    grad_accum = max(1, int(grad_accum))

    net.train()
    opt.zero_grad(set_to_none=True)
    for step in range(1, steps + 1):
        if n_seed:
            batch = random.choices(seed_rows, k=n_seed)
            if passages:
                fresh = [_fresh_pair(passages, i % 2 == 0) for i in range(2 * n_abstain)]
                batch += [r for r in fresh if r]
                if n_extra_pair:
                    pool_pair = qa_rows if step % 2 == 0 else abstain_rows
                    batch += random.choices(pool_pair, k=n_extra_pair)
            elif n_abstain:
                pool_pair = qa_rows if (qa_rows and step % 2 == 0) else abstain_rows
                batch += random.choices(abstain_rows, k=n_abstain) + random.choices(pool_pair, k=n_extra_pair)
            if deep_rows:
                batch += random.choices(deep_rows, k=n_deep)
            rem = max(0, batch_size - len(batch))
            if rem:
                pool = other_rows if (passages and other_rows) else pdf_rows
                batch += random.choices(pool, k=rem)
        else:
            batch = random.choices(train_rows, k=min(batch_size, len(train_rows)))
        src_t, dec_t, tgt_t, img_t, fig_y, dom_y, rel_y, ev_y = _make_seq_batch(
            batch, tok, cfg, data_dir, dom_to_id, device, fixed_pad=tpu
        )
        with torch.amp.autocast("cuda", enabled=use_cuda_amp):
            probs, fig_logits, dom_logits, ans_logit, rel_logits, ev_logit = net(src_t, dec_t, images=img_t, return_research=True)
            # Mean per row, then over rows: a short refusal weighs as much as a long answer.
            nll = F.nll_loss(torch.log(probs.clamp(min=1e-9)).transpose(1, 2), tgt_t, ignore_index=mdl.PAD_ID, reduction="none")
            weight = tgt_t.ne(mdl.PAD_ID).float()
            weight[:, :DECISION_TOKENS] *= DECISION_WEIGHT
            loss_lm = ((nll * weight).sum(1) / weight.sum(1)).mean()
            loss_fig = F.cross_entropy(fig_logits, fig_y) if img_t is not None else 0.0
            loss_dom = F.cross_entropy(dom_logits, dom_y, ignore_index=-100) if (dom_y != -100).any() else 0.0
            loss = loss_lm + 0.1 * loss_fig + 0.15 * loss_dom
            asked = torch.tensor([r["task"] in ("qa", "abstain") for r in batch], device=device)
            if asked.any():
                answerable = torch.tensor([float(r["task"] == "qa") for r in batch], device=device)
                loss = loss + 0.5 * F.binary_cross_entropy_with_logits(ans_logit[asked], answerable[asked])
            if (rel_y != -100).any():
                loss = loss + 0.25 * F.cross_entropy(rel_logits, rel_y, ignore_index=-100)
            has_ev = ev_y >= 0.0
            if has_ev.any():
                loss = loss + 0.20 * F.binary_cross_entropy_with_logits(ev_logit[has_ev], ev_y[has_ev])
            if ret_rows:
                rb = random.choices(ret_rows, k=min(batch_size, len(ret_rows)))
                q_ids, p_ids = _make_ret_batch(rb, tok, cfg, device, fixed_pad=tpu)
                sim = (net.embed_text(q_ids) @ net.embed_text(p_ids).T) * 14.0
                loss = loss + 0.25 * F.cross_entropy(sim, torch.arange(len(rb), device=device))
        scaled_loss = loss / grad_accum
        if use_cuda_amp:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()
        if step % grad_accum == 0 or step == steps:
            if use_cuda_amp:
                scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            if xm is not None:
                xm.optimizer_step(opt)
                sched.step()
            elif use_cuda_amp:
                prev_scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= prev_scale:
                    sched.step()
            else:
                opt.step()
                sched.step()
            opt.zero_grad(set_to_none=True)
        if step == 1 or step % max(25, steps // 10) == 0 or step == steps:
            print(f"step {step}/{steps} | loss={loss.item():.4f}")

    _, score_after, id_after = evaluate_exam(net, tok, cfg, data_dir, device, questions)
    print(f"{'task':14}{'before':>9}{'after':>9}")
    for t in sorted(score_after):
        print(f"{t:14}{score_before[t]:9.3f}{score_after[t]:9.3f}")
    print(f"Identity replies:\n{id_after}")
    checks = {
        "exam not worse": score_after["all"] >= score_before["all"],
        "identity": score_after["identity_ok"] >= 1.0,
        "refuses unanswerable": score_after.get("refused_ok", 1.0) >= MIN_ABSTAIN,
        "answers answerable": score_after.get("answered_ok", 1.0) >= MIN_ANSWERED,
    }
    promoted = all(checks.values())
    print("GATE:", "PROMOTE" if promoted else "HOLD (failed: " + ", ".join(k for k, ok in checks.items() if not ok) + ")")

    ckpt = {
        "cfg": net.cfg,
        "tokenizer": tok.state_dict(),
        "domains": domains,
        "state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
        "meta": {
            "name": manifest["name"],
            "creator": manifest["creator"],
            "stage": cfg["stage"],
            "stage_name": cfg["stage_name"],
            "params": net.param_count(),
            "score_before": score_before,
            "score_after": score_after,
            "promoted": promoted,
            "has_research_heads": True,
        },
    }
    out = Path(out)
    if not promoted and resume and out.exists() and out.resolve() == Path(resume).resolve():
        out = out.with_suffix(".hold.pt")  # never overwrite the good checkpoint we resumed from with a worse one
    torch.save(ckpt, out)
    report_path = out.parent / "training_report.json"
    report_path.write_text(json.dumps(ckpt["meta"], indent=2))
    kw = Path("/kaggle/working")
    if kw.exists() and out.resolve().parent != kw.resolve():
        shutil.copy2(out, kw / out.name)
        shutil.copy2(report_path, kw / "training_report.json")
        print(f"Copied output to {kw / out.name}")
    print(f"Saved {out} ({out.stat().st_size / 1e6:.2f} MB, {net.param_count():,} params)")
    return ckpt["meta"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train PagelvoNet from scratch on CUDA / Kaggle T4")
    p.add_argument("--data", default="dataset.zip", help="dataset.zip or extracted folder")
    p.add_argument("--resume", default=None, help="previous pagelvo_model.pt to expand and continue from")
    p.add_argument("--out", default="pagelvo_model.pt", help="output checkpoint path")
    p.add_argument("--stage", type=int, default=None, help="override architecture stage (0..5)")
    p.add_argument("--steps", type=int, default=None, help="override training steps")
    p.add_argument("--grad-accum", type=int, default=1, help="gradient accumulation steps")
    p.add_argument("--tpu", action="store_true", help="use torch_xla TPU with fixed-shape padding")
    p.add_argument("--seed", type=int, default=7, help="random seed")
    args = p.parse_args()
    train(
        args.data,
        out=args.out,
        resume=args.resume,
        stage_override=args.stage,
        steps_override=args.steps,
        seed=args.seed,
        grad_accum=args.grad_accum,
        tpu=args.tpu,
    )
