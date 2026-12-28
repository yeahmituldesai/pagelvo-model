"""PagelvoNet: Pagelvo's own multimodal Transformer trained 100% from scratch on Kaggle GPU T4.

No Ollama, no external pretrained LLMs. Starts at Stage 0 (Seed, ~0.9M params) knowing only
its name (Pagelvo), creator (Built by Raithymon), purpose, and task skills, and progressively
grows its vocabulary, hidden width, depth, heads, and parameters as PDFs are uploaded and evaluated.
"""
import heapq
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


FIGURE_TYPES = [
    "architecture diagram", "flowchart", "network or graph", "line chart", "bar chart",
    "scatter plot", "other chart", "table", "equation or proof", "code", "photo",
    "map", "schematic or circuit", "geometric drawing", "other",
]
RELATION_TYPES = ["unrelated", "agree", "disagree", "complementary"]

# Architecture ladder: (stage, name, min_docs, min_pages, min_eval, d_model, n_enc, n_dec, n_heads, d_ff, vocab_cap, steps)
MODEL_STAGES = [
    (0, "Seed",         0,   0,   0.00, 128, 2, 2, 4,  384,  1024,  500),
    (1, "Sprout",       1,   1,   0.00, 192, 3, 3, 4,  576,  3072,  600),
    (2, "Apprentice",   5,   30,  0.45, 256, 4, 4, 8,  1024, 6144,  1200),
    (3, "Researcher",  20,  150,  0.55, 384, 6, 6, 8,  1536, 12288, 2400),
    (4, "Specialist",  50,  400,  0.65, 512, 8, 8, 8,  2048, 20480, 4000),
    (5, "DeepResearch", 50, 400,  0.70, 512, 8, 8, 8,  2048, 24576, 5000),
]

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<cls>", "<sep>"]
PAD_ID, BOS_ID, EOS_ID, CLS_ID, SEP_ID = 0, 1, 2, 3, 4
# Words keep their leading space and never their punctuation, so "drought" is the same tokens in "under drought when" and
# in "drought?". The model can only look a question's words up in a passage if both are spelled with the same ids.
WORD_RE = re.compile(r" ?\w+| ?[^\w\s]+|\s+")


def stage_config(stage_idx):
    s = MODEL_STAGES[max(0, min(stage_idx, len(MODEL_STAGES) - 1))]
    return dict(
        stage=s[0],
        stage_name=s[1],
        d_model=s[5],
        n_enc=s[6],
        n_dec=s[7],
        n_heads=s[8],
        d_ff=s[9],
        vocab_cap=s[10],
        train_steps=s[11],
        max_len=512 if s[0] >= 5 else 384,
        img_size=128,
        num_fig_types=len(FIGURE_TYPES),
        num_rel_types=len(RELATION_TYPES),
    )


class PagelvoTokenizer:
    """Byte-level BPE tokenizer trained from scratch. Expanding appends new merges so old IDs never shift."""

    def __init__(self, merges=None):
        self.base_count = len(SPECIAL_TOKENS) + 256
        self.merges = list(merges or [])
        self._build_tables()

    def _build_tables(self):
        self._word_cache = {}
        self.id_to_bytes = {i: tok.encode("utf-8") for i, tok in enumerate(SPECIAL_TOKENS)}
        for b in range(256):
            self.id_to_bytes[len(SPECIAL_TOKENS) + b] = bytes([b])
        self.pair_to_id = {}
        for idx, (a, b) in enumerate(self.merges):
            new_id = self.base_count + idx
            self.pair_to_id[(a, b)] = new_id
            self.id_to_bytes[new_id] = self.id_to_bytes[a] + self.id_to_bytes[b]
        self.vocab_size = self.base_count + len(self.merges)

    def _encode_word(self, word_ids):
        ids = list(word_ids)
        while len(ids) >= 2:
            best_rank = None
            best_pos = -1
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = self.pair_to_id.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pos = i
            if best_pos < 0:
                break
            ids[best_pos:best_pos + 2] = [best_rank]
        return ids

    def grow(self, texts, target_vocab):
        """Learn additional BPE merges from texts up to target_vocab while keeping all existing token IDs fixed."""
        if self.vocab_size >= target_vocab:
            return self
        self._word_cache = {}
        words = Counter()
        for t in texts:
            for chunk in WORD_RE.findall(t):
                if len(chunk) <= 48:
                    words[chunk.encode("utf-8")] += 1
        vocab_words = {}
        for wb, freq in words.most_common(12000):
            base = [len(SPECIAL_TOKENS) + b for b in wb]
            seq = tuple(self._encode_word(base))
            vocab_words[seq] = vocab_words.get(seq, 0) + freq

        # Running pair counts: a merge only touches the words that contain it. Rescanning everything took minutes at 20k tokens.
        seqs, freqs = list(vocab_words), list(vocab_words.values())
        pairs, where = Counter(), defaultdict(set)
        for w, seq in enumerate(seqs):
            for p in zip(seq, seq[1:]):
                pairs[p] += freqs[w]
                where[p].add(w)

        def rank(p):
            """Most frequent first; among equals, the pair that occurs first."""
            first = min(where[p])
            seq = seqs[first]
            return -pairs[p], first, next(i for i in range(len(seq) - 1) if (seq[i], seq[i + 1]) == p)

        heap = [(rank(p), p) for p in pairs]
        heapq.heapify(heap)
        while self.vocab_size < target_vocab and heap:
            key, (a, b) = heapq.heappop(heap)
            if not where[(a, b)] or key != rank((a, b)):
                continue        # outdated: the current entry of this pair is elsewhere in the heap
            if -key[0] < 2:
                break
            new_id = self.vocab_size
            self.merges.append((a, b))
            self.pair_to_id[(a, b)] = new_id
            self.id_to_bytes[new_id] = self.id_to_bytes[a] + self.id_to_bytes[b]
            self.vocab_size += 1

            touched = set()
            for w in list(where[(a, b)]):
                seq, out, i = seqs[w], [], 0
                while i < len(seq):
                    if i < len(seq) - 1 and seq[i] == a and seq[i + 1] == b:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(seq[i])
                        i += 1
                for p in zip(seq, seq[1:]):
                    pairs[p] -= freqs[w]
                    where[p].discard(w)
                    touched.add(p)
                seqs[w] = tuple(out)
                for p in zip(out, out[1:]):
                    pairs[p] += freqs[w]
                    where[p].add(w)
                    touched.add(p)
            for p in touched:
                if where[p]:
                    heapq.heappush(heap, (rank(p), p))
        return self

    def encode(self, text, max_len=None):
        ids = []
        for chunk in WORD_RE.findall(text):
            if chunk not in self._word_cache:
                self._word_cache[chunk] = self._encode_word([len(SPECIAL_TOKENS) + b for b in chunk.encode("utf-8")])
            ids.extend(self._word_cache[chunk])
            if max_len and len(ids) >= max_len:
                break
        return ids[:max_len] if max_len else ids

    def encode_prompt(self, text, max_len):
        """[CLS] passage [SEP] question. Preserves the question and balances [1]/[2] when comparing two passages."""
        passage, mark, question = text.rpartition("\n\nQuestion:")
        if not mark:
            return [CLS_ID] + self.encode(text, max_len=max_len - 1)
        q = self.encode(mark.strip() + question, max_len=max_len // 2)
        budget = max(16, max_len - len(q) - 2)
        part1, sep2, part2 = passage.partition("\n[2] ")
        if sep2:
            half = max(8, budget // 2)
            p_ids = self.encode(part1, max_len=half) + self.encode(sep2 + part2, max_len=budget - half)
        else:
            p_ids = self.encode(passage, max_len=budget)
        return [CLS_ID] + p_ids + [SEP_ID] + q

    def decode(self, ids):
        buf = bytearray()
        for idx in ids:
            if idx in (PAD_ID, BOS_ID, EOS_ID, CLS_ID):
                continue
            if idx == SEP_ID:
                buf.extend(b"\n")
                continue
            buf.extend(self.id_to_bytes.get(int(idx), b""))
        return buf.decode("utf-8", errors="replace").strip()

    def state_dict(self):
        return {"merges": self.merges}

    @classmethod
    def from_state_dict(cls, data):
        return cls(merges=data.get("merges", []))


def image_to_tensor(image_path, size=128):
    im = Image.open(image_path).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr) if HAS_TORCH else arr


if HAS_TORCH:
    class MultiHeadAttention(nn.Module):
        def __init__(self, d_model, n_heads, dropout=0.1):
            super().__init__()
            self.d_model = d_model
            self.n_heads = n_heads
            self.d_head = d_model // n_heads
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_proj = nn.Linear(d_model, d_model, bias=False)
            self.out_proj = nn.Linear(d_model, d_model, bias=False)
            self.drop = nn.Dropout(dropout)

        def forward(self, q, k, v, key_padding_mask=None, causal=False):
            B, Tq, D = q.shape
            Tk = k.shape[1]
            qh = self.q_proj(q).view(B, Tq, self.n_heads, self.d_head).transpose(1, 2)
            kh = self.k_proj(k).view(B, Tk, self.n_heads, self.d_head).transpose(1, 2)
            vh = self.v_proj(v).view(B, Tk, self.n_heads, self.d_head).transpose(1, 2)
            scores = (qh @ kh.transpose(-2, -1)) / math.sqrt(self.d_head)
            if key_padding_mask is not None:
                scores = scores.masked_fill(key_padding_mask[:, None, None, :], -1e4)
            if causal:
                cmask = torch.triu(torch.ones(Tq, Tk, device=q.device, dtype=torch.bool), diagonal=1)
                scores = scores.masked_fill(cmask[None, None, :, :], -1e4)
            attn = F.softmax(scores, dim=-1)
            out = (self.drop(attn) @ vh).transpose(1, 2).contiguous().view(B, Tq, D)
            return self.out_proj(out), attn.mean(dim=1)

    class FeedForward(nn.Module):
        def __init__(self, d_model, d_ff, dropout=0.1):
            super().__init__()
            self.w1 = nn.Linear(d_model, d_ff)
            self.w2 = nn.Linear(d_ff, d_model)
            self.drop = nn.Dropout(dropout)

        def forward(self, x):
            return self.w2(self.drop(F.gelu(self.w1(x))))

    class EncoderBlock(nn.Module):
        def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
            super().__init__()
            self.norm1 = nn.LayerNorm(d_model)
            self.attn = MultiHeadAttention(d_model, n_heads, dropout)
            self.norm2 = nn.LayerNorm(d_model)
            self.ffn = FeedForward(d_model, d_ff, dropout)

        def forward(self, x, pad_mask=None):
            h = self.norm1(x)
            a, _ = self.attn(h, h, h, key_padding_mask=pad_mask)
            x = x + a
            return x + self.ffn(self.norm2(x))

    class DecoderBlock(nn.Module):
        def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
            super().__init__()
            self.norm1 = nn.LayerNorm(d_model)
            self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
            self.norm2 = nn.LayerNorm(d_model)
            self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
            self.norm3 = nn.LayerNorm(d_model)
            self.ffn = FeedForward(d_model, d_ff, dropout)

        def forward(self, x, enc_out, tgt_pad=None, src_pad=None):
            h = self.norm1(x)
            sa, _ = self.self_attn(h, h, h, key_padding_mask=tgt_pad, causal=True)
            x = x + sa
            ca, cross_w = self.cross_attn(self.norm2(x), enc_out, enc_out, key_padding_mask=src_pad)
            x = x + ca
            return x + self.ffn(self.norm3(x)), cross_w

    class PatchEncoder(nn.Module):
        def __init__(self, d_model):
            super().__init__()
            mid = max(32, d_model // 2)
            self.stem = nn.Sequential(
                nn.Conv2d(3, mid, kernel_size=4, stride=4),
                nn.GELU(),
                nn.Conv2d(mid, d_model, kernel_size=4, stride=4),
            )
            self.pos = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)

        def forward(self, img):
            x = self.stem(img)  # (B, D, 8, 8)
            x = x.flatten(2).transpose(1, 2)  # (B, 64, D)
            return x + self.pos[:, :x.shape[1]]

    class PagelvoNet(nn.Module):
        """From-scratch multimodal encoder-decoder with pointer-copy, dense retrieval, and diagram heads."""

        def __init__(self, cfg, vocab_size, num_domains=2):
            super().__init__()
            self.cfg = dict(cfg)
            self.cfg["vocab_size"] = vocab_size
            self.cfg["num_domains"] = max(2, num_domains)
            d = cfg["d_model"]
            self.tok_emb = nn.Embedding(vocab_size, d, padding_idx=PAD_ID)
            self.pos_emb = nn.Embedding(cfg["max_len"] + 8, d)
            self.match_emb = nn.Embedding(4, d)  # passage or question token, and does it occur in the other part?
            self.vision = PatchEncoder(d)
            self.enc_layers = nn.ModuleList([EncoderBlock(d, cfg["n_heads"], cfg["d_ff"]) for _ in range(cfg["n_enc"])])
            self.enc_norm = nn.LayerNorm(d)
            self.dec_layers = nn.ModuleList([DecoderBlock(d, cfg["n_heads"], cfg["d_ff"]) for _ in range(cfg["n_dec"])])
            self.dec_norm = nn.LayerNorm(d)
            self.lm_head = nn.Linear(d, vocab_size, bias=False)
            self.copy_gate = nn.Linear(d * 3, 1)
            self.fig_head = nn.Linear(d, cfg["num_fig_types"])
            self.dom_head = nn.Linear(d, self.cfg["num_domains"])
            self.ans_head = nn.Linear(d, 1)  # training signal only: does the passage answer the question?
            self.rel_head = nn.Linear(d, cfg.get("num_rel_types", len(RELATION_TYPES)))
            self.ev_head = nn.Linear(d, 1)   # empirical evidence strength score in [0, 1]

        def param_count(self):
            return sum(p.numel() for p in self.parameters())

        def encode(self, src_ids, images=None):
            B, T = src_ids.shape
            pos = torch.arange(T, device=src_ids.device).unsqueeze(0).expand(B, T)
            text_pad = src_ids.eq(PAD_ID)
            # Exact-match feature: a question word found nowhere in the passage is the evidence for "not answered here".
            in_q = src_ids.eq(SEP_ID).cumsum(dim=1) > 0
            other = in_q.unsqueeze(2) != in_q.unsqueeze(1)
            found = (src_ids.unsqueeze(2).eq(src_ids.unsqueeze(1)) & other).any(dim=2) & ~text_pad
            x = self.tok_emb(src_ids) + self.pos_emb(pos) + self.match_emb(in_q.long() * 2 + found.long())
            if images is not None:
                v = self.vision(images)
                x = torch.cat([x, v], dim=1)
                v_pad = torch.zeros(B, v.shape[1], device=src_ids.device, dtype=torch.bool)
                full_pad = torch.cat([text_pad, v_pad], dim=1)
            else:
                full_pad = text_pad
            for blk in self.enc_layers:
                x = blk(x, pad_mask=full_pad)
            x = self.enc_norm(x)
            return x, full_pad, text_pad

        def embed_text(self, src_ids):
            enc_out, full_pad, _ = self.encode(src_ids)
            mask = (~full_pad).float().unsqueeze(-1)
            pooled = (enc_out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            return F.normalize(pooled, dim=-1)

        def decode_probs(self, dec_ids, enc_out, full_pad, src_ids, text_len):
            B, Tt = dec_ids.shape
            pos = torch.arange(Tt, device=dec_ids.device).unsqueeze(0).expand(B, Tt)
            dec_emb = self.tok_emb(dec_ids) + self.pos_emb(pos)
            tgt_pad = dec_ids.eq(PAD_ID)
            h = dec_emb
            cross_w = None
            for blk in self.dec_layers:
                h, cross_w = blk(h, enc_out, tgt_pad=tgt_pad, src_pad=full_pad)
            h = self.dec_norm(h)
            vocab_probs = F.softmax(self.lm_head(h), dim=-1)

            # Pointer-generator copy over input text tokens (preserves numbers, names, and [n] citations)
            text_w = cross_w[:, :, :text_len]
            text_mask = (~src_ids.eq(PAD_ID)).float().unsqueeze(1)
            text_w = text_w * text_mask
            text_w = text_w / text_w.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            ctx = torch.bmm(cross_w, enc_out)
            p_gen = torch.sigmoid(self.copy_gate(torch.cat([h, ctx, dec_emb], dim=-1)))
            probs = p_gen * vocab_probs
            copy_w = (1.0 - p_gen) * text_w
            probs = probs.scatter_add(2, src_ids.unsqueeze(1).expand(B, Tt, text_len), copy_w)
            return probs, h

        def forward(self, src_ids, dec_ids, images=None, return_research=False):
            enc_out, full_pad, _ = self.encode(src_ids, images=images)
            probs, _ = self.decode_probs(dec_ids, enc_out, full_pad, src_ids, src_ids.shape[1])
            cls_rep = enc_out[:, 0]
            base = (probs, self.fig_head(cls_rep), self.dom_head(cls_rep), self.ans_head(cls_rep).squeeze(-1))
            if return_research:
                return base + (self.rel_head(cls_rep), self.ev_head(cls_rep).squeeze(-1))
            return base

        @torch.no_grad()
        def score_research(self, src_ids):
            self.eval()
            enc_out, _, _ = self.encode(src_ids)
            cls_rep = enc_out[:, 0]
            return self.rel_head(cls_rep), torch.sigmoid(self.ev_head(cls_rep).squeeze(-1))

        @torch.no_grad()
        def generate(self, src_ids, images=None, max_new_tokens=96, rep_penalty=1.2, no_repeat_ngram=3):
            self.eval()
            enc_out, full_pad, _ = self.encode(src_ids, images=images)
            B = src_ids.shape[0]
            out = torch.full((B, 1), BOS_ID, device=src_ids.device, dtype=torch.long)
            for _ in range(max_new_tokens):
                probs, _ = self.decode_probs(out, enc_out, full_pad, src_ids, src_ids.shape[1])
                step_probs = probs[:, -1].clone()
                for b in range(B):
                    seq = out[b].tolist()
                    if rep_penalty > 1.0:
                        for tid in set(seq[-20:]):
                            if tid >= 4:
                                step_probs[b, tid] /= rep_penalty
                    if no_repeat_ngram >= 2 and len(seq) >= no_repeat_ngram - 1:
                        prefix = seq[-(no_repeat_ngram - 1):]
                        for j in range(len(seq) - no_repeat_ngram + 1):
                            if seq[j:j + no_repeat_ngram - 1] == prefix:
                                step_probs[b, seq[j + no_repeat_ngram - 1]] = 0.0
                nxt = step_probs.argmax(dim=-1, keepdim=True)
                out = torch.cat([out, nxt], dim=1)
                if (nxt == EOS_ID).all():
                    break
            return out

        def grow_from(self, old):
            """Copy overlapping weights from a smaller PagelvoNet into this larger stage model."""
            def copy_overlap(dst_t, src_t):
                slices = tuple(slice(0, min(a, b)) for a, b in zip(dst_t.shape, src_t.shape))
                dst_t.data[slices].copy_(src_t.data[slices])

            old_sd = old.state_dict()
            new_sd = self.state_dict()
            for name, dst_p in new_sd.items():
                if name in old_sd:
                    copy_overlap(dst_p, old_sd[name])

            # Dampen brand-new deeper layers so initial expansion behaves smoothly like the prior stage.
            for idx in range(len(old.enc_layers), len(self.enc_layers)):
                self.enc_layers[idx].attn.out_proj.weight.data.mul_(1e-3)
                self.enc_layers[idx].ffn.w2.weight.data.mul_(1e-3)
            for idx in range(len(old.dec_layers), len(self.dec_layers)):
                self.dec_layers[idx].self_attn.out_proj.weight.data.mul_(1e-3)
                self.dec_layers[idx].cross_attn.out_proj.weight.data.mul_(1e-3)
                self.dec_layers[idx].ffn.w2.weight.data.mul_(1e-3)
            return self


    class PagelvoEngine:
        """Local PyTorch runtime for a trained PagelvoNet checkpoint (pagelvo_model.pt)."""

        def __init__(self, ckpt_path):
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            self.meta = ckpt.get("meta", {})
            self.tokenizer = PagelvoTokenizer.from_state_dict(ckpt["tokenizer"])
            self.domains = ckpt.get("domains", [])
            self.model = PagelvoNet(ckpt["cfg"], self.tokenizer.vocab_size, max(2, len(self.domains))).to(self.device)
            res = self.model.load_state_dict(ckpt["state_dict"], strict=False)
            research_keys = {"rel_head.weight", "rel_head.bias", "ev_head.weight", "ev_head.bias"}
            bad_missing = [k for k in res.missing_keys if k not in research_keys]
            if bad_missing or res.unexpected_keys:
                raise RuntimeError(f"Incompatible state_dict (missing={bad_missing}, unexpected={res.unexpected_keys})")
            self.has_research_heads = not res.missing_keys and bool(self.meta.get("has_research_heads", True))
            self.model.eval()

        def param_count(self):
            return self.model.param_count()

        @torch.no_grad()
        def embed(self, texts):
            max_len = self.model.cfg["max_len"]
            out = []
            for i in range(0, len(texts), 16):
                batch = texts[i:i + 16]
                enc = [[CLS_ID] + self.tokenizer.encode(t, max_len=max_len - 1) for t in batch]
                L = max(len(x) for x in enc)
                ids = torch.tensor([x + [PAD_ID] * (L - len(x)) for x in enc], device=self.device, dtype=torch.long)
                out.append(self.model.embed_text(ids).cpu().numpy())
            return np.vstack(out).astype(np.float32)

        @torch.no_grad()
        def generate(self, prompt, image_path=None, max_new_tokens=96):
            max_len = self.model.cfg["max_len"]
            toks = self.tokenizer.encode_prompt(prompt, max_len)
            src = torch.tensor([toks], device=self.device, dtype=torch.long)
            img = image_to_tensor(image_path, self.model.cfg["img_size"]).unsqueeze(0).to(self.device) if image_path else None
            out = self.model.generate(src, images=img, max_new_tokens=max_new_tokens)[0].tolist()
            return self.tokenizer.decode(out)

        @torch.no_grad()
        def classify_relation(self, text_a, text_b):
            prompt = (
                f"[1] {text_a[:900]}\n[2] {text_b[:900]}\n\n"
                "Question: Compare [1] and [2] for agreement, conflict, or gap.\nAnswer from the source."
            )
            toks = self.tokenizer.encode_prompt(prompt, self.model.cfg["max_len"])
            src = torch.tensor([toks], device=self.device, dtype=torch.long)
            rel_logits, _ = self.model.score_research(src)
            probs = F.softmax(rel_logits[0], dim=-1).cpu().tolist()
            idx = int(max(range(len(probs)), key=lambda i: probs[i]))
            return dict(
                label=RELATION_TYPES[idx],
                probs={name: round(float(p), 4) for name, p in zip(RELATION_TYPES, probs)},
            )

        @torch.no_grad()
        def score_evidence(self, text):
            toks = self.tokenizer.encode_prompt(f"[1] {text[:1200]}\n\nQuestion: Evaluate empirical evidence strength.", self.model.cfg["max_len"])
            src = torch.tensor([toks], device=self.device, dtype=torch.long)
            _, ev_prob = self.model.score_research(src)
            return float(ev_prob[0].item())

        @torch.no_grad()
        def analyse_figure(self, prompt, image_path):
            max_len = self.model.cfg["max_len"]
            toks = self.tokenizer.encode_prompt(prompt, max_len)
            src = torch.tensor([toks], device=self.device, dtype=torch.long)
            img = image_to_tensor(image_path, self.model.cfg["img_size"]).unsqueeze(0).to(self.device)
            enc_out, full_pad, _ = self.model.encode(src, images=img)
            fig_idx = int(self.model.fig_head(enc_out[:, 0]).argmax(dim=-1).item())
            out = self.model.generate(src, images=img, max_new_tokens=96)[0].tolist()
            summary = self.tokenizer.decode(out)
            return dict(
                type=FIGURE_TYPES[fig_idx],
                summary=summary or "No summary generated yet.",
                components=[],
                relations=[],
                axes=[],
                findings=[],
                unclear=[],
                unverified=[],
            )
else:
    PagelvoNet = None
    PagelvoEngine = None


def find_checkpoint(home):
    for p in [Path(home) / "pagelvo_model.pt", Path(__file__).parent / "pagelvo_model.pt"]:
        if p.exists():
            return p
    return None
