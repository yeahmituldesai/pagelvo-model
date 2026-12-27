"""From-scratch trainer for PagelvoNet (Built by Raithymon) on Kaggle GPU T4 or local CUDA.

    python train.py --data dataset.zip --out pagelvo_model.pt
    python train.py --data dataset.zip --resume prev_pagelvo_model.pt --out pagelvo_model.pt
"""
import argparse
import json
import math
import random
import re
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
SEED_SHARE = 0.25  # part of every batch replayed from the seed rows once PDFs are in the mix

FIG_TO_ID = {t: i for i, t in enumerate(mdl.FIGURE_TYPES)}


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
    toks = [mdl.CLS_ID] + tok.encode(prompt, max_len=cfg["max_len"] - 1)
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
    scores = {t: sum(v) / len(v) for t, v in by.items()} | {"all": sum(sum(v) for v in by.values()) / max(1, len(rows)), "identity_ok": id_ok}
    return said, scores, id_reply


def _encoded(row, key, tok, text, max_len):
    """Tokenise a row once and keep the ids on it: BPE in Python is slower than the GPU step itself."""
    if key not in row:
        row[key] = tok.encode(text, max_len=max_len)
    return row[key]


def _make_seq_batch(rows, tok, cfg, data_dir, dom_to_id, device):
    srcs, decs, tgts, imgs, has_img, fig_y, dom_y = [], [], [], [], False, [], []
    for r in rows:
        s = [mdl.CLS_ID] + _encoded(r, "_src", tok, r["prompt"], cfg["max_len"] - 1)
        a = _encoded(r, "_ans", tok, r["answer"], 140)
        srcs.append(s)
        decs.append([mdl.BOS_ID] + a)
        tgts.append(a + [mdl.EOS_ID])
        fig_y.append(FIG_TO_ID.get(r.get("fig_type", "other"), len(mdl.FIGURE_TYPES) - 1))
        dom_y.append(dom_to_id.get(r.get("domain"), -100))
        if r.get("image"):
            has_img = True
            imgs.append(mdl.image_to_tensor(data_dir / r["image"], cfg["img_size"]))
        else:
            imgs.append(torch.zeros(3, cfg["img_size"], cfg["img_size"]))
    ls, lt = max(len(x) for x in srcs), max(len(x) for x in tgts)
    src_t = torch.tensor([x + [mdl.PAD_ID] * (ls - len(x)) for x in srcs], device=device, dtype=torch.long)
    dec_t = torch.tensor([x + [mdl.PAD_ID] * (lt - len(x)) for x in decs], device=device, dtype=torch.long)
    tgt_t = torch.tensor([x + [mdl.PAD_ID] * (lt - len(x)) for x in tgts], device=device, dtype=torch.long)
    img_t = torch.stack(imgs).to(device) if has_img else None
    return src_t, dec_t, tgt_t, img_t, torch.tensor(fig_y, device=device), torch.tensor(dom_y, device=device)


def _make_ret_batch(rows, tok, cfg, device):
    qs = [[mdl.CLS_ID] + _encoded(r, "_q", tok, "Query: " + r["query"], 64) for r in rows]
    ps = [[mdl.CLS_ID] + _encoded(r, "_p", tok, r["passage"], cfg["max_len"] - 1) for r in rows]
    lq, lp = max(len(x) for x in qs), max(len(x) for x in ps)
    return (
        torch.tensor([x + [mdl.PAD_ID] * (lq - len(x)) for x in qs], device=device, dtype=torch.long),
        torch.tensor([x + [mdl.PAD_ID] * (lp - len(x)) for x in ps], device=device, dtype=torch.long),
    )


def train(data_path, out="pagelvo_model.pt", resume=None, stage_override=None, steps_override=None, seed=7):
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_rows = _load_jsonl(data_dir / "train.jsonl")
    val_rows = _load_jsonl(data_dir / "val.jsonl")
    ret_rows = _load_jsonl(data_dir / "retrieval.jsonl")
    corpus = (data_dir / "corpus.txt").read_text(encoding="utf-8").splitlines()
    domains = manifest.get("domains", [])
    dom_to_id = {d: i for i, d in enumerate(domains)}

    if resume and Path(resume).exists():
        old_ckpt = torch.load(resume, map_location="cpu", weights_only=False)
        tok = mdl.PagelvoTokenizer.from_state_dict(old_ckpt["tokenizer"]).grow(corpus, cfg["vocab_cap"])
        old_net = mdl.PagelvoNet(old_ckpt["cfg"], old_ckpt["cfg"]["vocab_size"], max(2, len(old_ckpt.get("domains", []))))
        old_net.load_state_dict(old_ckpt["state_dict"])
        net = mdl.PagelvoNet(cfg, tok.vocab_size, max(2, len(domains))).grow_from(old_net).to(device)
        print(f"Expanded PagelvoNet: {old_net.param_count():,} -> {net.param_count():,} params (Stage {cfg['stage']}: {cfg['stage_name']})")
    else:
        tok = mdl.PagelvoTokenizer().grow(corpus, cfg["vocab_cap"])
        net = mdl.PagelvoNet(cfg, tok.vocab_size, max(2, len(domains))).to(device)
        print(f"Initialized PagelvoNet from scratch: {net.param_count():,} params (Stage {cfg['stage']}: {cfg['stage_name']}, device={device})")

    questions = val_rows[:40]
    _, score_before, id_before = evaluate_exam(net, tok, cfg, data_dir, device, questions)
    print("Exam before:", {k: round(v, 3) for k, v in score_before.items()})

    batch_size = 8 if cfg["d_model"] <= 256 else 4
    lr = 5e-4 if cfg["d_model"] <= 256 else 3e-4
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    warmup = max(1, min(100, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup)))
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    seed_rows = [r for r in train_rows if r["task"] == "seed"]
    pdf_rows = [r for r in train_rows if r["task"] != "seed"]
    n_seed = max(1, round(batch_size * SEED_SHARE)) if pdf_rows and seed_rows else 0

    net.train()
    for step in range(1, steps + 1):
        if n_seed:
            batch = random.choices(seed_rows, k=n_seed) + random.choices(pdf_rows, k=batch_size - n_seed)
        else:
            batch = random.choices(train_rows, k=min(batch_size, len(train_rows)))
        src_t, dec_t, tgt_t, img_t, fig_y, dom_y = _make_seq_batch(batch, tok, cfg, data_dir, dom_to_id, device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            probs, fig_logits, dom_logits = net(src_t, dec_t, images=img_t)
            loss_lm = F.nll_loss(torch.log(probs.clamp(min=1e-9)).view(-1, probs.shape[-1]), tgt_t.view(-1), ignore_index=mdl.PAD_ID)
            loss_fig = F.cross_entropy(fig_logits, fig_y) if img_t is not None else 0.0
            loss_dom = F.cross_entropy(dom_logits, dom_y, ignore_index=-100) if (dom_y != -100).any() else 0.0
            loss = loss_lm + 0.1 * loss_fig + 0.15 * loss_dom
            if ret_rows:
                rb = random.choices(ret_rows, k=min(batch_size, len(ret_rows)))
                q_ids, p_ids = _make_ret_batch(rb, tok, cfg, device)
                sim = (net.embed_text(q_ids) @ net.embed_text(p_ids).T) * 14.0
                loss = loss + 0.25 * F.cross_entropy(sim, torch.arange(len(rb), device=device))
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step == 1 or step % max(25, steps // 10) == 0 or step == steps:
            print(f"step {step}/{steps} | loss={loss.item():.4f}")

    _, score_after, id_after = evaluate_exam(net, tok, cfg, data_dir, device, questions)
    print(f"{'task':12}{'before':>9}{'after':>9}")
    for t in sorted(score_after):
        print(f"{t:12}{score_before[t]:9.3f}{score_after[t]:9.3f}")
    print(f"Identity replies:\n{id_after}")
    promoted = score_after["all"] >= score_before["all"] and score_after["identity_ok"] >= 1.0
    print("GATE:", "PROMOTE" if promoted else "HOLD")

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
        },
    }
    out = Path(out)
    if not promoted and resume and out.exists() and out.resolve() == Path(resume).resolve():
        out = out.with_suffix(".hold.pt")  # never overwrite the good checkpoint we resumed from with a worse one
    torch.save(ckpt, out)
    Path("training_report.json").write_text(json.dumps(ckpt["meta"], indent=2))
    print(f"Saved {out} ({out.stat().st_size / 1e6:.2f} MB, {net.param_count():,} params)")
    return ckpt["meta"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train PagelvoNet from scratch on CUDA / Kaggle T4")
    p.add_argument("--data", default="dataset.zip", help="dataset.zip or extracted folder")
    p.add_argument("--resume", default=None, help="previous pagelvo_model.pt to expand and continue from")
    p.add_argument("--out", default="pagelvo_model.pt", help="output checkpoint path")
    p.add_argument("--stage", type=int, default=None, help="override architecture stage (0..4)")
    p.add_argument("--steps", type=int, default=None, help="override training steps")
    p.add_argument("--seed", type=int, default=7, help="random seed")
    args = p.parse_args()
    train(args.data, out=args.out, resume=args.resume, stage_override=args.stage, steps_override=args.steps, seed=args.seed)
