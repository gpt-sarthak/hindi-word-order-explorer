"""
server.py

FastAPI server for the Hindi Word Order Explorer.

Accepts a Hindi sentence, parses it with Stanza (UD Hindi model),
generates word-order variants, and scores each with:
  - Dependency Length (DL)
  - Trigram surprisal
  - LSTM surprisal
  - PCFG surprisal (chunk-based)

Run:
    uvicorn server:app --host 0.0.0.0 --port 5001

Then open:
    http://localhost:5001

Models are loaded from the models/ directory. Run scripts/download_models.py
on first setup to fetch them from S3.

First run will also download the Stanza Hindi model (~500 MB) automatically.
"""

import os
import sys
import asyncio

import torch
import stanza
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from indic_transliteration import sanscript
import uvicorn

# ── Paths ─────────────────────────────────────────────────────
ROOT       = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(ROOT, "static")

TRIGRAM_PATH  = os.path.join(ROOT, "models", "trigram.pkl")
LSTM_PATH     = os.path.join(ROOT, "models", "base_model.pt")
VOCAB_PATH    = os.path.join(ROOT, "models", "vocab.pkl")
TREEBANK_PATH = os.path.join(ROOT, "models", "hi_hdtb-ud-train.conllu")

# ── Add feature_extraction and data packages to path ─────────
sys.path.insert(0, ROOT)

from feature_extraction.trigram_features import (
    load_trigram_model,
    sentence_trigram_surprisal,
)
from feature_extraction.lstm_features import (
    load_vocab,
    load_lstm_model,
    sentence_lstm_surprisal,
    get_device,
)
from feature_extraction.pcfg_features import (
    build_pcfg_from_trees,
    extract_trees_from_conllu,
    sentence_log_prob_inside,
)
from data.hutb_loader import (
    generate_variants_subtrees,
    get_construction_type,
    is_valid_treebank_sentence,
)

# ── Load models at startup ────────────────────────────────────
print("Loading trigram model...")
trigram_model = load_trigram_model(TRIGRAM_PATH)
print("  Done.")

print("Loading LSTM model...")
device = get_device()
raw_vocab = load_vocab(VOCAB_PATH)
word2idx  = raw_vocab["word2idx"]
lstm_model, device = load_lstm_model(LSTM_PATH, len(word2idx), device)
print("  Done.")

print("Building PCFG from HUTB treebank (~30s)...")
_trees = extract_trees_from_conllu(TREEBANK_PATH)
pcfg_model = build_pcfg_from_trees(_trees)
del _trees
print("  Done.")

print("Loading Stanza Hindi parser...")
try:
    from stanza.resources.common import DEFAULT_MODEL_DIR as _stanza_default_dir
    _stanza_hi_dir = os.path.join(_stanza_default_dir, "hi")
except Exception:
    _stanza_hi_dir = os.path.join(os.path.expanduser("~"), "stanza_resources", "hi")
if not os.path.exists(_stanza_hi_dir):
    print("  Hindi model not found locally — downloading (~500 MB)...")
    stanza.download("hi", verbose=False)
    print("  Download complete.")
else:
    print("  Using cached model at:", _stanza_hi_dir)
nlp = stanza.Pipeline(
    "hi",
    processors="tokenize,pos,lemma,depparse",
    verbose=False,
    use_gpu=torch.cuda.is_available(),
    download_method=stanza.DownloadMethod.REUSE_RESOURCES,
)
print("  Done.")


# ── Helpers ───────────────────────────────────────────────────

def stanza_to_tokens(doc):
    if not doc.sentences:
        return []
    sent = max(doc.sentences, key=lambda s: len(s.words))
    tokens = []
    for word in sent.words:
        tokens.append({
            "id":       word.id,
            "word":     word.text,
            "lemma":    word.lemma or word.text,
            "upos":     word.upos  or "_",
            "feats":    word.feats or "_",
            "head":     word.head,
            "deprel":   word.deprel or "_",
            "chunk_id": None,
        })
    return tokens


def compute_dl(tokens):
    return sum(abs(t["id"] - t["head"]) for t in tokens if t["head"] != 0)


def remap_dl(tokens, order):
    tokens_by_id = {t["id"]: t for t in tokens}
    position_map = {orig_id: new_pos + 1 for new_pos, orig_id in enumerate(order)}
    total = 0
    for orig_id in order:
        orig_head = tokens_by_id[orig_id]["head"]
        if orig_head == 0:
            continue
        new_pos  = position_map[orig_id]
        new_head = position_map.get(orig_head, 0)
        total   += abs(new_pos - new_head)
    return total


def get_variant_construction(tokens, order):
    tokens_by_id = {t["id"]: t for t in tokens}
    position_map = {orig_id: new_pos + 1 for new_pos, orig_id in enumerate(order)}
    remapped = []
    for new_pos, orig_id in enumerate(order):
        tok = dict(tokens_by_id[orig_id])
        tok["id"]   = new_pos + 1
        orig_head   = tokens_by_id[orig_id]["head"]
        tok["head"] = position_map.get(orig_head, 0) if orig_head != 0 else 0
        remapped.append(tok)
    return get_construction_type(remapped)


def compute_arc_changes(tokens, order):
    tokens_by_id = {t["id"]: t for t in tokens}
    position_map = {orig_id: new_pos + 1 for new_pos, orig_id in enumerate(order)}
    changes = []
    for t in tokens:
        if t["head"] == 0:
            continue
        ref_len = abs(t["id"] - t["head"])
        var_len = abs(position_map[t["id"]] - position_map.get(t["head"], 0))
        if ref_len != var_len:
            changes.append({
                "word":    t["word"],
                "head":    tokens_by_id[t["head"]]["word"],
                "deprel":  t["deprel"],
                "ref_len": ref_len,
                "var_len": var_len,
                "delta":   var_len - ref_len,
            })
    return changes


def score_pcfg(sentence_text):
    try:
        return round(sentence_log_prob_inside(sentence_text, pcfg_model), 2)
    except Exception:
        return None


def _analyze_sentence(sentence_text, max_variants=20):
    sentence_text = sentence_text.strip()
    if not sentence_text:
        return {"error": "Please provide a Hindi sentence."}, 400

    try:
        doc = nlp(sentence_text)
    except Exception as e:
        return {"error": f"Parsing failed: {e}"}, 500

    tokens = stanza_to_tokens(doc)
    if not tokens:
        return {"error": "Could not tokenise the sentence."}, 400

    if not is_valid_treebank_sentence(tokens):
        root = next((t for t in tokens if t["head"] == 0), None)
        reasons = []
        if root and root["upos"] not in {"VERB", "AUX"}:
            reasons.append("the main verb must be a VERB or AUX")
        from data.hutb_loader import (
            has_negative_marker, is_declarative, is_projective,
            SUBJECT_RELS, OBJECT_RELS
        )
        if has_negative_marker(tokens):
            reasons.append("sentence contains a negative marker (नहीं/न/मत)")
        if not is_declarative(tokens):
            reasons.append("sentence appears to be a question")
        if not is_projective(tokens):
            reasons.append("dependency tree is non-projective")
        if root:
            root_deps = [t for t in tokens if t["head"] == root["id"]]
            if not any(t["deprel"] in SUBJECT_RELS for t in root_deps):
                reasons.append("no subject directly attached to the main verb")
            if not any(t["deprel"] in OBJECT_RELS for t in root_deps):
                reasons.append("no object directly attached to the main verb — try a transitive sentence")
            preverbal = [t for t in root_deps if t["id"] < root["id"] and t["deprel"] != "punct"]
            if len(preverbal) < 2:
                reasons.append("fewer than 2 preverbal phrases — need at least subject + object before the verb")

        msg = "Sentence doesn't meet requirements for variant generation"
        if reasons:
            msg += ": " + "; ".join(reasons) + "."
        else:
            msg += "."
        return {
            "error":  msg,
            "parsed": [{"word": t["word"], "upos": t["upos"], "deprel": t["deprel"], "head": t["head"]} for t in tokens],
        }, 422

    variants_raw = generate_variants_subtrees(tokens, max_variants=max_variants)
    if not variants_raw:
        return {"error": "No variants could be generated for this sentence."}, 422

    ref_surface      = " ".join(t["word"] for t in tokens)
    ref_trigram      = sentence_trigram_surprisal(ref_surface, trigram_model)
    ref_lstm         = sentence_lstm_surprisal(ref_surface, lstm_model, word2idx, device)
    ref_dl           = compute_dl(tokens)
    ref_pcfg         = score_pcfg(ref_surface)
    ref_construction = get_construction_type(tokens)

    arcs = [
        {"id": t["id"], "word": t["word"], "upos": t["upos"],
         "head": t["head"], "deprel": t["deprel"]}
        for t in tokens
    ]

    ref_order    = [t["id"] for t in tokens]
    variants_out = []
    for v in variants_raw:
        tri    = sentence_trigram_surprisal(v["sentence"], trigram_model)
        lst    = sentence_lstm_surprisal(v["sentence"], lstm_model, word2idx, device)
        dl_v   = remap_dl(tokens, v["order"])
        pcfg_v = score_pcfg(v["sentence"])
        ctype  = get_variant_construction(tokens, v["order"])
        arc_ch = compute_arc_changes(tokens, v["order"])
        moved_ids = {
            tok_id for i, tok_id in enumerate(v["order"])
            if tok_id != ref_order[i]
        }
        variants_out.append({
            "sentence":     v["sentence"],
            "trigram":      round(tri,  2),
            "lstm":         round(lst,  2),
            "dl":           dl_v,
            "pcfg":         pcfg_v,
            "construction": ctype,
            "order":        v["order"],
            "moved_ids":    list(moved_ids),
            "arc_changes":  arc_ch,
        })

    parse_info = [
        {"word": t["word"], "upos": t["upos"], "deprel": t["deprel"],
         "head": t["head"], "id": t["id"]}
        for t in tokens
    ]

    return {
        "reference": {
            "sentence":     ref_surface,
            "trigram":      round(ref_trigram, 2),
            "lstm":         round(ref_lstm,    2),
            "dl":           ref_dl,
            "pcfg":         ref_pcfg,
            "construction": ref_construction,
            "arcs":         arcs,
        },
        "variants": variants_out,
        "parse":    parse_info,
    }, 200


def _process_batch(sentences):
    out = []
    for sent_text in sentences:
        sent_text = (sent_text or "").strip()
        if not sent_text:
            out.append({"sentence": sent_text, "error": "empty"})
            continue
        result, status = _analyze_sentence(sent_text)
        if status != 200:
            out.append({"sentence": sent_text, "error": result.get("error", "unknown error")})
            continue
        ref = result["reference"]
        vs  = result["variants"]
        out.append({
            "sentence":    ref["sentence"],
            "construction": ref["construction"],
            "n_variants":  len(vs),
            "ref_trigram": ref["trigram"],
            "ref_lstm":    ref["lstm"],
            "ref_dl":      ref["dl"],
            "ref_pcfg":    ref["pcfg"],
            "min_trigram": min((v["trigram"] for v in vs), default=None),
            "min_lstm":    min((v["lstm"]    for v in vs), default=None),
            "min_dl":      min((v["dl"]      for v in vs), default=None),
            "min_pcfg":    min((v["pcfg"]    for v in vs if v["pcfg"] is not None), default=None),
            "error":       None,
        })
    return out


# ── Request models ────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    sentence: str = ""
    context: str = ""
    max_variants: int = 20

class BatchRequest(BaseModel):
    sentences: list[str] = []


# ── FastAPI app ───────────────────────────────────────────────

app = FastAPI(title="Hindi Word Order Explorer")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/transliterate")
async def transliterate(q: str = ""):
    text = q.strip().lower()
    if not text:
        return {"result": ""}
    hindi = sanscript.transliterate(text, sanscript.ITRANS, sanscript.DEVANAGARI)
    hindi = hindi.replace("् ", " ").replace("्।", "।").rstrip("्")
    return {"result": hindi}


@app.post("/analyze")
async def analyze(req: AnalyzeRequest):
    loop = asyncio.get_running_loop()
    result, status = await loop.run_in_executor(
        None, _analyze_sentence, req.sentence, req.max_variants
    )
    return JSONResponse(content=result, status_code=status)


@app.post("/batch")
async def batch(req: BatchRequest):
    if not isinstance(req.sentences, list):
        return JSONResponse(content={"error": "sentences must be a list"}, status_code=400)
    loop = asyncio.get_running_loop()
    out = await loop.run_in_executor(None, _process_batch, req.sentences)
    return JSONResponse(content=out, status_code=200)


# Mount static files last so API routes take priority
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")


# ── Entry point ───────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Hindi Word Order Explorer")
    print("  Open: http://localhost:5001")
    print("  API docs: http://localhost:5001/docs")
    print("=" * 60 + "\n")
    uvicorn.run("server:app", host="0.0.0.0", port=5001, reload=False)
