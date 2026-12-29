"""Local open-weight LLM connector for Pagelvo (llama.cpp server, Ollama, or llama-cpp-python).

Keeps everything 100% local on this computer (default http://127.0.0.1:8080/v1).
When no local 4B/8B server or GGUF model is active, Pagelvo falls back seamlessly
to PagelvoNet (84.6M) + explain.py with zero delay.
"""
import json
import os
import re
import time
from pathlib import Path

import requests

import scraper

SYSTEM_IDENTITY = (
    "You are Pagelvo, built by Raithymon. You are an AI safety and scientific research assistant. "
    "Never claim to be Qwen, Alibaba, ChatGPT, Claude, or any other assistant. "
    "If asked who you are, who built you, or what model you are, always state that you are Pagelvo, built by Raithymon. "
    "Explain clearly in easy language. Every factual statement about a document MUST cite its bracket number "
    "like [1] or [2] and use only information present in the provided sources. "
    "If the provided sources do not answer the question, reply: The source does not answer this."
)

THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)
OTHER_IDENTITY_RE = re.compile(
    r"\b(?:i am|i'm|called|named|created by|made by|built by|developed by|trained by)\b[^.\n]{0,40}\b(?:qwen|alibaba(?:\s+cloud)?|tongyi|openai|chatgpt|anthropic|claude|google|gemini)\b",
    re.I,
)


def _clean_reply(text):
    text = THINK_RE.sub("", text or "").strip()
    if OTHER_IDENTITY_RE.search(text):
        text = OTHER_IDENTITY_RE.sub("I am Pagelvo, built by Raithymon", text)
    return re.sub(r"\n{3,}", "\n\n", text)


class LocalLLM:
    """Thin local client for a fine-tuned Qwen3/Qwen3.5 4B (or 8B) GGUF running via llama-server or llama-cpp-python."""

    def __init__(self, home):
        scraper._load_dotenv()
        self.home = Path(home)
        self.url = (os.getenv("PAGELVO_LLM_URL") or "http://127.0.0.1:8080/v1").rstrip("/")
        self.model = os.getenv("PAGELVO_LLM_MODEL") or "pagelvo-4b"
        self._gguf = None
        self._probe_ts = 0.0
        self._server_ok = False
        self._server_model = self.model

    def _find_gguf(self):
        for name in ("pagelvo_4b.gguf", "pagelvo_4b_q4_k_m.gguf", "pagelvo_model.gguf"):
            for base in (self.home, self.home.parent):
                p = base / name
                if p.exists():
                    return p
        return None

    def status(self, force=False):
        now = time.time()
        if force or now - self._probe_ts > 10.0:
            self._probe_ts = now
            self._server_ok = False
            try:
                r = requests.get(f"{self.url}/models", timeout=0.4)
                if r.ok:
                    data = r.json().get("data") or []
                    if data:
                        self._server_model = data[0].get("id") or self.model
                    self._server_ok = True
            except Exception:
                self._server_ok = False
        if self._server_ok:
            return dict(available=True, backend="llama-server", model=self._server_model, url=self.url)
        gguf = self._find_gguf()
        if gguf:
            try:
                import llama_cpp  # noqa: F401
                return dict(available=True, backend="llama-cpp-python", model=gguf.name, url=str(gguf))
            except ImportError:
                return dict(available=False, backend="gguf-found-no-server", model=gguf.name, url=str(gguf))
        return dict(available=False, backend="none", model=None, url=self.url)

    def available(self):
        return self.status()["available"]

    def generate(self, system_prompt, user_prompt, max_tokens=420, temperature=0.2):
        st = self.status()
        if not st["available"]:
            return None
        if st["backend"] == "llama-server":
            payload = {
                "model": st["model"],
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            try:
                r = requests.post(f"{self.url}/chat/completions", json=payload, timeout=90)
                if r.ok:
                    choices = r.json().get("choices") or []
                    if choices:
                        return _clean_reply((choices[0].get("message") or {}).get("content", ""))
            except Exception:
                return None
            return None

        if st["backend"] == "llama-cpp-python":
            if self._gguf is None:
                from llama_cpp import Llama
                self._gguf = Llama(model_path=st["url"], n_ctx=4096, n_gpu_layers=-1, verbose=False)
            res = self._gguf.create_chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return _clean_reply(((res.get("choices") or [{}])[0].get("message") or {}).get("content", ""))
        return None

    def answer_identity(self, question):
        """Answer an identity question via the 4B brain, enforcing strict Pagelvo / Raithymon identity."""
        reply = self.generate(SYSTEM_IDENTITY, f"Identity & skills query: {question}", max_tokens=180, temperature=0.1)
        if not reply or "pagelvo" not in reply.lower() or "raithymon" not in reply.lower():
            return None
        if re.search(r"\b(?:qwen|alibaba|tongyi)\b", reply, re.I) and "not " not in reply.lower():
            return None
        return reply

    def answer_from_passages(self, question, sources):
        """Synthesize a plain-language, [n]-cited answer strictly from retrieved passages."""
        if not sources or not self.available():
            return None
        ctx = "\n\n".join(
            f"[{i}] ({s.get('title', 'source')}, p. {s.get('page', '?')}): {s['text'][:650]}"
            for i, s in enumerate(sources[:6], 1)
        )
        prompt = (
            f"{ctx}\n\n"
            f"Question: {question}\n"
            "Write a clear, easy-language answer using ONLY the facts above. "
            "Put [1], [2], etc. at the end of every factual sentence. "
            "If the sources do not contain the answer, reply exactly: The source does not answer this."
        )
        return self.generate(SYSTEM_IDENTITY, prompt, max_tokens=360, temperature=0.15)

    def evaluate_sections(self, sec_a, sec_b, topic=""):
        """Deep cross-document comparison between section [A] and section [B] in JSON."""
        if not self.available():
            return None
        prompt = (
            f"Topic: {topic or 'shared research topic'}\n"
            f"[A] {sec_a['title']} — {sec_a['section']} (p. {sec_a['page_start']}):\n"
            f"Claims: {sec_a['claims']}\nMethods: {sec_a['methods']}\nResults: {sec_a['results']}\nLimits: {sec_a['limits']}\n\n"
            f"[B] {sec_b['title']} — {sec_b['section']} (p. {sec_b['page_start']}):\n"
            f"Claims: {sec_b['claims']}\nMethods: {sec_b['methods']}\nResults: {sec_b['results']}\nLimits: {sec_b['limits']}\n\n"
            "Compare [A] and [B] in easy language. Return ONLY valid JSON with keys:\n"
            '{"agreements": ["...[A][B]."], "disagreements": ["...[A][B]."], "stronger_evidence": "...[A][B].", "uncovered_gaps": ["...[A]."]}'
        )
        raw = self.generate(SYSTEM_IDENTITY, prompt, max_tokens=420, temperature=0.15)
        if not raw:
            return None
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
            if isinstance(data, dict) and "stronger_evidence" in data:
                return dict(
                    agreements=[str(x).strip() for x in (data.get("agreements") or []) if str(x).strip()][:2],
                    disagreements=[str(x).strip() for x in (data.get("disagreements") or []) if str(x).strip()][:2],
                    stronger_evidence=str(data.get("stronger_evidence") or "").strip(),
                    uncovered_gaps=[str(x).strip() for x in (data.get("uncovered_gaps") or []) if str(x).strip()][:2],
                )
        except Exception:
            return None
        return None

    def propose_hypothesis(self, src_m, src_g, shared_concepts, target=""):
        """Draft a grounded, testable candidate research idea bridging method [M] and gap [G]."""
        if not self.available():
            return None
        prompt = (
            f"Topic: {target or ', '.join(shared_concepts[:4]) or 'AI safety'}\n"
            f"[M] Method source — {src_m['title']} ({src_m['section']}, p. {src_m['page_start']}):\n"
            f"{src_m['methods'] or src_m['claims']}\n\n"
            f"[G] Gap/Limit source — {src_g['title']} ({src_g['section']}, p. {src_g['page_start']}):\n"
            f"{src_g['limits'] or src_g['claims']}\n\n"
            "Propose ONE concrete, testable new research idea bridging [M] to solve [G] in easy language. "
            "Return ONLY valid JSON with keys:\n"
            '{"idea": "...[M]...[G].", "reasoning": "...[M][G].", "how_to_test": "...[G]...[M]."}'
        )
        raw = self.generate(SYSTEM_IDENTITY, prompt, max_tokens=360, temperature=0.25)
        if not raw:
            return None
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
            if isinstance(data, dict) and data.get("idea") and data.get("how_to_test"):
                return dict(
                    idea=str(data["idea"]).strip(),
                    reasoning=str(data.get("reasoning") or "").strip(),
                    how_to_test=str(data["how_to_test"]).strip(),
                )
        except Exception:
            return None
        return None
