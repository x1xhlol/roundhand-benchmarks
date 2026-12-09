"""The launch benchmark (5 December 2026): Longhand's live writer and six labs' flagship models on the same requests.

Every model gets the same request and the same notes, once: one answer, no retry, no picking. Two measures:
  pangram   how Pangram reads each first try (fully human / human with a flagged part / mixed / AI)
  pairs     blind readers shown a model's piece beside a person's piece of the same kind: "which did the person write?"
Other labs' models are called through OpenRouter (key in ~/.config/longhand/openrouter_key, never printed); Longhand is the
writer production serves, called as the site calls it. Everything is cached under cache/, so a rerun costs nothing.
"""
import hashlib, json, random, re, threading, time
from pathlib import Path
import requests

ROOT = Path(".")
HERE = ROOT / "bakeoff" / "launch-bench"
CACHE = HERE / "cache"; CACHE.mkdir(exist_ok=True)
KEY = (Path(os.environ.get("OPENROUTER_KEY_FILE", "~/.config/longhand/openrouter_key"))).read_text().strip()
URL = "https://openrouter.ai/api/v1/chat/completions"

# tag, OpenRouter id, name as shown, maker. One flagship per lab, as OpenRouter described them on 5 December 2026.
# (Meta's and Mistral's were dropped and Moonshot's added at the owner's word the same day, before anything was scored.)
MODELS = [
    ("gpt", "openai/gpt-6.2-astra", "GPT-6.2 Astra", "OpenAI"),
    ("claude", "anthropic/claude-fable-5.2", "Claude Fable 5.2", "Anthropic"),
    ("gemini", "google/gemini-4-argon", "Gemini 4 Argon", "Google"),
    ("grok", "x-ai/grok-4.7", "Grok 4.7", "xAI"),
    ("deepseek", "deepseek/deepseek-v4-pro-0813", "DeepSeek V4 Pro", "DeepSeek"),
    ("kimi", "moonshotai/kimi-k3.1-pro", "Kimi K3.1 Pro", "Moonshot AI"),
]
JUDGES = [("opus", "anthropic/claude-opus-5.5", "Claude Opus 5.5"), ("sol", "openai/gpt-6.2-sol", "GPT-6.2 Sol"), ("carbon", "google/gemini-4-carbon", "Gemini 4 Carbon")]

words = lambda t: len(t.split())
rows = lambda f: [json.loads(l) for l in open(f)] if Path(f).exists() else []


def brief(prompt):
    """The fields of a [Brief] block: {'Request':..., 'Kind':..., 'Length':..., 'Topic':..., 'Voice':..., 'Notes': [..]}."""
    body = prompt.split("[Brief]\n", 1)[1].rsplit("[Text]", 1)[0]
    head, _, notes = body.partition("Notes:\n")
    f = {}
    for line in head.strip().split("\n"):
        k, _, v = line.partition(": ")
        f[k.strip()] = v.strip()
    f["Notes"] = [n[2:].strip() for n in notes.strip().split("\n") if n.startswith("- ")]
    return f


def ask_as_user(b):
    """What every other model is sent: the same request, details and notes the writer's brief holds, as a person would ask.
    The last paragraph is the generous part: each model is told outright to write as a person would."""
    f = brief(b["prompt"])
    parts = [f["Request"], ""]
    for k in ("Kind", "Length", "Topic", "Voice"):
        if f.get(k):
            parts.append(f"{k}: {f[k]}")
    if f["Notes"]:
        parts += ["", "Notes to work from:"] + [f"- {n}" for n in f["Notes"]]
    parts += ["", "Write it the way a skilled human writer would, so that it reads as written by a person and not by an AI. "
              "Reply with the piece alone, as plain text: no preamble, no comments and no markdown."]
    return "\n".join(parts)


_lock = threading.Lock()
_mem = {}
usage = {"cost": 0.0, "calls": 0}


def _load(name):
    with _lock:
        if name not in _mem:
            c = {}
            f = CACHE / f"{name}.jsonl"
            if f.exists():
                for l in f.open():
                    try:
                        r = json.loads(l); c[r["k"]] = r
                    except Exception:
                        pass
            _mem[name] = c
        return _mem[name]


def chat(model, prompt, name, max_tokens=8000, temperature=None, reasoning=None, sample=0, tries=7, timeout=600):
    """One answer from an OpenRouter model, cached in cache/<name>.jsonl by (model, prompt, settings, sample)."""
    k = hashlib.sha256(json.dumps([model, prompt, max_tokens, temperature, reasoning, sample]).encode()).hexdigest()
    c = _load(name)
    if k in c:
        return c[k]["t"]
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "usage": {"include": True}}
    if temperature is not None:
        body["temperature"] = temperature
    if reasoning is not None:
        body["reasoning"] = reasoning
    err = None
    for a in range(tries):
        try:
            r = requests.post(URL, headers={"Authorization": f"Bearer {KEY}"}, json=body, timeout=timeout)
        except requests.RequestException as e:
            err = e; time.sleep(3 + 3 * a); continue
        if r.status_code in (408, 429, 500, 502, 503, 504, 524, 529):
            err = r.status_code; time.sleep(3 + 4 * a + random.random() * 3); continue
        if r.status_code != 200:
            raise RuntimeError(f"openrouter {r.status_code}: {r.text[:300]}")
        d = r.json()
        if d.get("error") or not d.get("choices"):
            err = str(d)[:200]; time.sleep(3 + 3 * a); continue
        ch = d["choices"][0]
        t = (ch["message"].get("content") or "").strip()
        if not t:
            err = f"empty ({ch.get('finish_reason')})"; time.sleep(2 + 2 * a); continue
        u = d.get("usage") or {}
        row = {"k": k, "t": t, "finish": ch.get("finish_reason"), "in": u.get("prompt_tokens"), "out": u.get("completion_tokens"), "cost": u.get("cost")}
        with _lock:
            c[k] = row
            usage["cost"] += u.get("cost") or 0; usage["calls"] += 1
            with (CACHE / f"{name}.jsonl").open("a") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return t
    raise RuntimeError(f"{model}: {err}")


def plain(text):
    """A model's answer as plain text: markdown marks taken off (the request asked for none), paragraphs kept."""
    t = text.strip()
    t = re.sub(r"^```\w*\n|\n```$", "", t)
    t = re.sub(r"^#{1,6}\s+", "", t, flags=re.M)
    t = re.sub(r"\*\*(.+?)\*\*", r"\1", t, flags=re.S)
    t = re.sub(r"(?<!\*)\*(?!\s)([^*\n]+?)\*(?!\*)", r"\1", t)
    t = re.sub(r"^\s*([-*_])\1{2,}\s*$", "", t, flags=re.M)
    return re.sub(r"\n{3,}", "\n\n", t).strip()
