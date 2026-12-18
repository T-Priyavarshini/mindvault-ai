from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parent
app = Flask(__name__, static_folder="static")
DATA_FILE = ROOT / "knowledge.json"


class CharTokenizer:
    """The supplied tokenizer is a literal character vocabulary, not BPE."""
    def __init__(self, path: Path):
        raw = json.loads(path.read_text(encoding="utf-8"))
        self.vocab: dict[str, int] = raw["vocab"]
        self.inverse = {v: k for k, v in self.vocab.items()}
        self.unk = self.vocab["<unk>"]
        self.bos = self.vocab["<s>"]
        self.eos = self.vocab["</s>"]

    def encode(self, text: str, add_bos: bool = True) -> list[int]:
        ids = [self.vocab.get(ch, self.unk) for ch in text]
        return ([self.bos] + ids) if add_bos else ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self.inverse.get(i, "") for i in ids
                       if i not in (self.bos, self.eos, self.vocab.get("<pad>")))


class ModelRuntime:
    """Checkpoint-compatible pre-norm causal Transformer; never downloads weights."""
    def __init__(self):
        self.available = False
        self.error = None
        self.model = None
        try:
            import torch
            globals()["torch"] = torch
            from torch import nn
            cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
            self.tokenizer = CharTokenizer(ROOT / "tokenizer.json")

            class Attention(nn.Module):
                def __init__(self, d: int, heads: int):
                    super().__init__()
                    self.n_heads, self.head_dim = heads, d // heads
                    self.q_proj, self.k_proj = nn.Linear(d, d), nn.Linear(d, d)
                    self.v_proj, self.out_proj = nn.Linear(d, d), nn.Linear(d, d)

                def forward(self, x):
                    b, n, d = x.shape
                    split = lambda p: p(x).view(b, n, self.n_heads, self.head_dim).transpose(1, 2)
                    q, k, v = split(self.q_proj), split(self.k_proj), split(self.v_proj)
                    scores = q @ k.transpose(-2, -1) / (self.head_dim ** 0.5)
                    causal = torch.triu(torch.ones(n, n, device=x.device, dtype=torch.bool), diagonal=1)
                    scores = scores.masked_fill(causal, float("-inf"))
                    y = scores.softmax(dim=-1) @ v
                    return self.out_proj(y.transpose(1, 2).contiguous().view(b, n, d))

            class FeedForward(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.net = nn.Sequential(nn.Linear(cfg["d_model"], cfg["d_ff"]), nn.GELU(),
                                             nn.Linear(cfg["d_ff"], cfg["d_model"]))
                def forward(self, x): return self.net(x)

            class Block(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.ln1, self.ln2 = nn.LayerNorm(cfg["d_model"]), nn.LayerNorm(cfg["d_model"])
                    self.attn = Attention(cfg["d_model"], cfg["n_heads"])
                    self.ff = FeedForward()
                def forward(self, x):
                    x = x + self.attn(self.ln1(x))
                    return x + self.ff(self.ln2(x))

            class TinyTransformer(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.token_embeddings = nn.Embedding(cfg["vocab_size"], cfg["d_model"])
                    self.pos_embeddings = nn.Embedding(cfg["max_seq_len"], cfg["d_model"])
                    self.layers = nn.ModuleList([Block() for _ in range(cfg["n_layers"])])
                    self.ln_final = nn.LayerNorm(cfg["d_model"])
                    self.lm_head = nn.Linear(cfg["d_model"], cfg["vocab_size"])
                def forward(self, ids):
                    pos = torch.arange(ids.shape[1], device=ids.device)
                    x = self.token_embeddings(ids) + self.pos_embeddings(pos)
                    for layer in self.layers: x = layer(x)
                    return self.lm_head(self.ln_final(x))

            self.model = TinyTransformer()
            state = torch.load(ROOT / "model.pth", map_location="cpu", weights_only=True)
            self.model.load_state_dict(state, strict=True)
            self.model.eval()
            self.available = True
            self.torch = torch
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def generate(self, prompt: str, max_new_tokens: int = 72) -> str | None:
        if not self.available:
            return None
        ids = self.tokenizer.encode(prompt)[-127:]
        prompt_length = len(ids)
        with self.torch.inference_mode():
            for _ in range(max_new_tokens):
                x = self.torch.tensor([ids[-128:]], dtype=self.torch.long)
                logits = self.model(x)[0, -1]
                # Greedy decode makes local model output repeatable.
                nxt = int(logits.argmax().item())
                if nxt == self.tokenizer.eos: break
                ids.append(nxt)
        return self.tokenizer.decode(ids[prompt_length:]).strip()


def load_knowledge() -> list[dict[str, Any]]:
    if not DATA_FILE.exists():
        initial = json.loads((ROOT / "personal_dataset.json").read_text(encoding="utf-8"))
        rows = [{"id": str(uuid.uuid4()), "category": k.replace("_", " ").title(),
                 "content": str(v), "source": "initial dataset"} for k, v in initial.items()]
        save_knowledge(rows)
        return rows
    try:
        rows = json.loads(DATA_FILE.read_text(encoding="utf-8"))
        return rows if isinstance(rows, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def save_knowledge(rows):
    DATA_FILE.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def retrieve(query: str, rows: list[dict[str, Any]], limit: int = 4):
    # Word overlap retrieval: deterministic, local, and easy to inspect.
    terms = set(re.findall(r"[a-z0-9]+", query.lower())) - {"what", "who", "where", "when", "tell", "about", "the", "is", "are", "my", "me", "do", "i", "and", "of", "in", "for"}
    aliases = {
        "education": {"education", "college", "university", "degree", "school", "study", "studied"},
        "skills": {"skill", "skills", "technical", "technology", "stack", "tools"},
        "projects": {"project", "projects", "built", "build", "created"},
        "career_details": {"career", "job", "work", "experience", "internship", "intern"},
        "certifications": {"certification", "certifications", "certificate", "certificates"},
        "achievements": {"achievement", "achievements", "award", "awards", "winner", "published"},
        "name": {"profile", "personal", "name", "who"},
    }
    for key, words in aliases.items():
        if terms & words:
            terms.update(words)
    ranked = []
    for row in rows:
        text = f"{row.get('category', '')} {row.get('content', '')}".lower()
        words = set(re.findall(r"[a-z0-9]+", text))
        score = len(terms & words)
        if score: ranked.append((score, row))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [row for _, row in ranked[:limit]]


runtime = ModelRuntime()


@app.get("/")
def index():
    return send_from_directory(ROOT / "static", "index.html")


@app.get("/api/status")
def status():
    return jsonify({"model_loaded": runtime.available,
                    "model_note": runtime.error if not runtime.available else "Checkpoint loaded with strict state-dict matching.",
                    "knowledge_count": len(load_knowledge())})


@app.post("/api/chat")
def chat():
    body = request.get_json(silent=True) or {}
    question = str(body.get("message", "")).strip()
    if not question: return jsonify({"error": "Write a question first."}), 400
    hits = retrieve(question, load_knowledge())
    if hits:
        answer = "\n\n".join(f"**{row['category']}:** {row['content']}" for row in hits)
        source = "retrieval"
        # Keep retrieved facts authoritative, and expose model output separately.
        model_output = runtime.generate("Context: " + " ".join(r["content"] for r in hits) + "\nQuestion: " + question + "\nAnswer:")
    else:
        generated = runtime.generate("Question: " + question + "\nAnswer:")
        answer = (generated if generated and len(generated) > 1 else
                  "I couldn't find that in your saved knowledge. Add a fact in the Knowledge panel and ask again.")
        source = "model" if generated and len(generated) > 1 else "fallback"
        if source == "model": answer += "\n\n*Experimental SLM output; verify before relying on it.*"
    return jsonify({"answer": answer, "source": source, "model_output": model_output if hits else None, "model_loaded": runtime.available,
                    "sources": [{"category": r["category"], "content": r["content"]} for r in hits]})


@app.get("/api/knowledge")
def get_knowledge(): return jsonify(load_knowledge())


@app.post("/api/knowledge")
def add_knowledge():
    body = request.get_json(silent=True) or {}
    category, content = str(body.get("category", "")).strip(), str(body.get("content", "")).strip()
    if not category or not content: return jsonify({"error": "Category and information are required."}), 400
    rows = load_knowledge(); row = {"id": str(uuid.uuid4()), "category": category, "content": content, "source": "saved knowledge"}
    rows.insert(0, row); save_knowledge(rows); return jsonify(row), 201


@app.post("/api/knowledge/import")
def import_knowledge():
    body = request.get_json(silent=True) or {}
    items = body.get("items")
    if not isinstance(items, list) or not items:
        return jsonify({"error": "Choose a non-empty JSON array."}), 400
    imported = []
    for item in items:
        if not isinstance(item, dict):
            return jsonify({"error": "Each item must have a category and content."}), 400
        category = str(item.get("category", "")).strip()
        content = str(item.get("content", "")).strip()
        if not category or not content:
            return jsonify({"error": "Each item must have a category and content."}), 400
        imported.append({"id": str(uuid.uuid4()), "category": category,
                         "content": content, "source": "imported backup"})
    rows = load_knowledge()
    rows = imported + rows
    save_knowledge(rows)
    return jsonify({"imported": len(imported)}), 201


@app.put("/api/knowledge/<item_id>")
def edit_knowledge(item_id):
    body = request.get_json(silent=True) or {}; rows = load_knowledge()
    row = next((r for r in rows if r.get("id") == item_id), None)
    if row is None: return jsonify({"error": "Knowledge item not found."}), 404
    row["category"] = str(body.get("category", row["category"])).strip()
    row["content"] = str(body.get("content", row["content"])).strip()
    save_knowledge(rows); return jsonify(row)


@app.delete("/api/knowledge/<item_id>")
def delete_knowledge(item_id):
    rows = load_knowledge(); kept = [r for r in rows if r.get("id") != item_id]
    if len(rows) == len(kept): return jsonify({"error": "Knowledge item not found."}), 404
    save_knowledge(kept); return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)
