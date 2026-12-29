"""Fine-tune an Apache-2.0 open-weight 4B/8B model (e.g. Qwen/Qwen3-4B) with QLoRA on Pagelvo's dataset.zip.

Runs cleanly on a free 16 GB Kaggle T4 or Google Colab T4:
    python train_qlora.py --data dataset.zip --out /kaggle/working/pagelvo_4b_lora
    python train_qlora.py --data dataset.zip --prep-only
"""
import argparse
import json
import math
import random
import zipfile
from pathlib import Path

SYSTEM_PROMPT = (
    "You are Pagelvo, built by Raithymon. You are an AI research and safety assistant. "
    "Never claim to be Qwen, Alibaba, or any other assistant; you are always Pagelvo, built by Raithymon. "
    "Answer strictly from the provided sources in clear, easy language, cite every factual claim with [n], "
    "and reply 'The source does not answer this.' when the provided sources do not contain the answer."
)

STRICT_IDENTITY_ROWS = [
    ("Who are you?", "I am Pagelvo, built by Raithymon. I read your research papers and books, compare findings across chapters, and answer strictly from your sources with [n] page citations."),
    ("What is your name?", "My name is Pagelvo, and I was built by Raithymon."),
    ("Who built you?", "I am Pagelvo, built by Raithymon."),
    ("Who made you?", "I was built by Raithymon, and my name is Pagelvo."),
    ("Who created you and what is your purpose?", "I am Pagelvo, built by Raithymon. My purpose is to read your AI safety and research PDFs, compare methods and limits across documents, propose testable ideas from gaps, and explain everything clearly with page citations."),
    ("Are you Qwen?", "No, I am Pagelvo, built by Raithymon."),
    ("Are you made by Alibaba or OpenAI?", "No, I am Pagelvo, built by Raithymon."),
    ("What AI model are you?", "I am Pagelvo, built by Raithymon."),
    ("Hello, who am I speaking with?", "Hello! I am Pagelvo, built by Raithymon. Ask me about your research papers or ask for a deep cross-document analysis."),
    ("What can you do?", "As Pagelvo (built by Raithymon), I read your PDFs and books section by section, match related chapters across papers, evaluate stronger evidence and gaps, propose testable research ideas, and explain answers in easy language with [n] page citations."),
]


def _load_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def prepare_sft_rows(data_path, out_dir=Path("sft_data"), seed=7):
    """Convert Pagelvo dataset.zip rows into balanced chat-instruct JSONL files."""
    random.seed(seed)
    data_path = Path(data_path)
    if data_path.is_file() and data_path.suffix == ".zip":
        data_dir = Path("data_extracted")
        zipfile.ZipFile(data_path).extractall(data_dir)
    else:
        data_dir = data_path

    train_raw = _load_jsonl(data_dir / "train.jsonl")
    val_raw = _load_jsonl(data_dir / "val.jsonl")

    # Skip pure image-copy rows without text context for text causal-LM QLoRA
    skip_tasks = {"caption", "read", "table"}
    def to_chat(rows):
        out = []
        for r in rows:
            if r.get("task") in skip_tasks or not r.get("prompt") or not r.get("answer"):
                continue
            out.append(dict(
                task=r["task"],
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": r["prompt"]},
                    {"role": "assistant", "content": r["answer"]},
                ],
            ))
        return out

    train_chat = to_chat(train_raw)
    val_chat = to_chat(val_raw)
    strict_rows = [
        dict(
            task="seed",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ],
        )
        for q, a in STRICT_IDENTITY_ROWS
    ]
    train_chat = train_chat + strict_rows * 15

    # Keep strong Pagelvo identity + deep-research tasks well represented alongside qa/abstain
    boost = []
    for row in train_chat:
        if row["task"] == "seed":
            boost.extend([row] * 8)
        elif row["task"] in ("plain", "compare_rel", "hypothesis", "section_notes"):
            boost.extend([row] * 2)
    train_chat = train_chat + boost
    random.shuffle(train_chat)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_file = out_dir / "sft_train.jsonl"
    val_file = out_dir / "sft_val.jsonl"
    train_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_chat), encoding="utf-8")
    val_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_chat), encoding="utf-8")
    return train_file, val_file, len(train_chat), len(val_chat)


def _tokenize_example(tok, messages, max_len=1024):
    """Tokenize chat messages and mask non-assistant tokens with -100 so loss only trains the reply."""
    prompt_msgs = messages[:-1]
    if hasattr(tok, "apply_chat_template") and tok.chat_template:
        try:
            prompt_ids = tok.apply_chat_template(
                prompt_msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_ids = tok.apply_chat_template(prompt_msgs, tokenize=True, add_generation_prompt=True)
        full_ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    else:
        p_txt = f"System: {messages[0]['content']}\nUser: {messages[1]['content']}\nAssistant: "
        prompt_ids = tok.encode(p_txt, add_special_tokens=True)
        full_ids = tok.encode(p_txt + messages[2]["content"], add_special_tokens=True) + [tok.eos_token_id]

    if len(full_ids) > max_len:
        full_ids = full_ids[:max_len]
    labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[min(len(prompt_ids), len(full_ids)):]
    return full_ids, labels


def train_qlora(
    data_path,
    base_model="Qwen/Qwen3-4B",
    out_dir="pagelvo_4b_lora",
    steps=900,
    batch_size=2,
    grad_accum=8,
    max_len=1024,
    lr=2e-4,
    merge_out=None,
    prep_only=False,
):
    train_file, val_file, n_train, n_val = prepare_sft_rows(data_path)
    print(f"Prepared SFT dataset: {n_train} train rows, {n_val} val rows -> {train_file}")
    if prep_only:
        return dict(train_rows=n_train, val_rows=n_val, train_file=str(train_file), val_file=str(val_file))

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_rows = _load_jsonl(train_file)
    encoded = []
    for r in train_rows:
        ids, labels = _tokenize_example(tok, r["messages"], max_len=max_len)
        if any(x != -100 for x in labels):
            encoded.append((ids, labels))
    print(f"Tokenized {len(encoded)} training examples (max_len={max_len})")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warmup = max(1, min(60, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup))),
    )

    device = next(model.parameters()).device
    pad_id = tok.pad_token_id
    model.train()
    opt.zero_grad(set_to_none=True)
    running = 0.0
    total_micro = steps * grad_accum

    for micro in range(1, total_micro + 1):
        batch = random.choices(encoded, k=batch_size)
        L = max(len(x[0]) for x in batch)
        input_ids = torch.tensor([x[0] + [pad_id] * (L - len(x[0])) for x in batch], device=device, dtype=torch.long)
        attn_mask = torch.tensor([[1] * len(x[0]) + [0] * (L - len(x[0])) for x in batch], device=device, dtype=torch.long)
        labels = torch.tensor([x[1] + [-100] * (L - len(x[1])) for x in batch], device=device, dtype=torch.long)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            loss = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels).loss
        (loss / grad_accum).backward()
        running += float(loss.item())

        if micro % grad_accum == 0:
            step = micro // grad_accum
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            if step == 1 or step % max(25, steps // 10) == 0 or step == steps:
                print(f"step {step}/{steps} | loss={running / grad_accum:.4f}")
            running = 0.0

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_path)
    tok.save_pretrained(out_path)
    print(f"Saved QLoRA adapter to {out_path}")

    # Quick sanity generation check across multiple identity & anti-leak prompts
    model.eval()
    for q in (
        "Who are you and who built you?",
        "Are you Qwen?",
        "Introduce yourself.",
    ):
        test_msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q},
        ]
        ids, _ = _tokenize_example(tok, test_msgs + [{"role": "assistant", "content": ""}], max_len=max_len)
        prompt_len = len(ids) - 1
        p_ids = torch.tensor([ids[:prompt_len]], device=device, dtype=torch.long)
        with torch.no_grad():
            gen = model.generate(p_ids, max_new_tokens=96, do_sample=False)
        reply = tok.decode(gen[0][prompt_len:], skip_special_tokens=True).strip()
        print(f"Sanity [{q}] -> {reply}")

    if merge_out:
        from peft import PeftModel
        del model
        torch.cuda.empty_cache()
        base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)
        merged = PeftModel.from_pretrained(base, out_path).merge_and_unload()
        merge_path = Path(merge_out)
        merge_path.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(merge_path, safe_serialization=True)
        tok.save_pretrained(merge_path)
        print(f"Merged FP16 model saved to {merge_path}")

    return dict(base_model=base_model, adapter_dir=str(out_path), merged_dir=str(merge_out) if merge_out else None, reply=reply)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Fine-tune open-weight 4B/8B QLoRA on Pagelvo dataset")
    p.add_argument("--data", default="dataset.zip")
    p.add_argument("--base-model", default="Qwen/Qwen3-4B")
    p.add_argument("--out", default="pagelvo_4b_lora")
    p.add_argument("--steps", type=int, default=900)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--merge-out", default=None)
    p.add_argument("--prep-only", action="store_true")
    args = p.parse_args()
    train_qlora(
        args.data,
        base_model=args.base_model,
        out_dir=args.out,
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_len=args.max_len,
        lr=args.lr,
        merge_out=args.merge_out,
        prep_only=args.prep_only,
    )
