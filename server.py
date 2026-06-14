"""
server.py

FastAPI server for the Hindi Word Order Explorer.

Accepts a Hindi sentence, parses it with Stanza (UD Hindi model),
generates word-order variants, and scores each with:
  - Dependency Length (DL)
  - Trigram surprisal
  - LSTM surprisal
  - PCFG surprisal (Berkeley DS-PS; live-scored via berkeleyParser.jar for novel sentences)

Run:
    uvicorn server:app --host 0.0.0.0 --port 5001

Then open:
    http://localhost:5001

Models are loaded from the models/ directory. Run scripts/download_models.py
on first setup to fetch them from S3.

First run will also download the Stanza Hindi model (~500 MB) automatically.
"""

import copy
import csv
import io
import json
import os
import sys
import asyncio
import functools
import subprocess
import uuid
import pyarrow.parquet as pq

import torch
import stanza
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from stanza.utils.conll import CoNLL as _StanzaCoNLL
from pydantic import BaseModel
from indic_transliteration import sanscript
import uvicorn

# ── Paths ─────────────────────────────────────────────────────
ROOT       = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(ROOT, "static")

TRIGRAM_PATH     = os.path.join(ROOT, "models", "trigram.pkl")
LSTM_PATH        = os.path.join(ROOT, "models", "base_model.pt")
VOCAB_PATH       = os.path.join(ROOT, "models", "vocab.pkl")
TREEBANK_PATH    = os.path.join(ROOT, "models", "hi_hdtb-ud-train.conllu")
FEATURES_PARQUET = os.path.join(ROOT, "static", "features.parquet")
BERKELEY_JAR     = os.path.join(ROOT, "tools", "berkeleyParser.jar")
BERKELEY_GRAMMAR = os.path.join(ROOT, "tools", "hdtb_dsps_grammar")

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
from data.hutb_loader import (
    generate_variants_subtrees,
    get_construction_type,
    is_valid_treebank_sentence,
    has_negative_marker,
    is_declarative,
    is_projective,
    SUBJECT_RELS,
    OBJECT_RELS,
)
from feature_extraction.is_features import (
    _is_score_for_sentence,
    _context_word_set,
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

print("Loading Berkeley DS-PS PCFG lookup from features.parquet...")
_pcfg_ref_lookup: dict = {}
_pcfg_var_lookup: dict = {}
try:
    _tbl = pq.read_table(
        FEATURES_PARQUET,
        columns=["reference", "variant",
                 "berkeley_pcfg_reference_dsps", "berkeley_pcfg_variant_dsps"],
    )
    _d = _tbl.to_pydict()
    for i in range(len(_d["reference"])):
        r, v  = _d["reference"][i], _d["variant"][i]
        rs, vs = _d["berkeley_pcfg_reference_dsps"][i], _d["berkeley_pcfg_variant_dsps"][i]
        if r not in _pcfg_ref_lookup and rs is not None:
            _pcfg_ref_lookup[r] = float(rs)
        if v not in _pcfg_var_lookup and vs is not None:
            _pcfg_var_lookup[v] = float(vs)
    del _tbl, _d
    print(f"  {len(_pcfg_ref_lookup):,} ref sentences, {len(_pcfg_var_lookup):,} variants indexed.")
except Exception as _e:
    print(f"  Warning: could not load PCFG lookup ({_e}); PCFG scores will be unavailable.")

print("Building previous-sentence map from treebank...")
def _build_prev_sent_map(path):
    sents = []
    try:
        with open(path, encoding="utf-8") as _f:
            for _line in _f:
                if _line.startswith("# text = "):
                    sents.append(_line[len("# text = "):].rstrip("\n"))
    except Exception:
        pass
    return {sents[i]: sents[i - 1] for i in range(1, len(sents))}

prev_sent_map = _build_prev_sent_map(TREEBANK_PATH)
print(f"  {len(prev_sent_map):,} sentences mapped.")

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


# ── Adaptive LSTM ─────────────────────────────────────────────

def _adapt_one_step(sentence_str, model, vocab, dev, lr=0.01):
    """One SGD step on sentence_str to adapt the model (van Schijndel & Linzen 2018)."""
    words = sentence_str.split()
    if len(words) < 2:
        return
    indices = [vocab.get(w, vocab.get("<UNK>", 0)) for w in words]
    inp = torch.tensor(indices[:-1]).unsqueeze(0).to(dev)
    tgt = torch.tensor(indices[1:]).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    model.train()
    opt.zero_grad()
    logits, _ = model(inp)
    loss = torch.nn.CrossEntropyLoss()(logits.view(-1, logits.size(-1)), tgt)
    loss.backward()
    opt.step()
    model.eval()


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
    # Paper (Ranjan & van Schijndel 2024): dependency length = count of
    # *intervening* words between head and dependent, i.e. |i - head| - 1,
    # so adjacent (neighbouring) words contribute 0. Summed over all arcs.
    return sum(abs(t["id"] - t["head"]) - 1 for t in tokens if t["head"] != 0)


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
        total   += abs(new_pos - new_head) - 1   # intervening-word count (neighbours = 0)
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
        ref_len = abs(t["id"] - t["head"]) - 1
        var_len = abs(position_map[t["id"]] - position_map.get(t["head"], 0)) - 1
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


def score_pcfg(surface, is_ref=True):
    """Look up pre-computed Berkeley DS-PS PCFG score; fall back to live scoring."""
    lookup = _pcfg_ref_lookup if is_ref else _pcfg_var_lookup
    val = lookup.get(surface)
    if val is not None:
        return round(val, 2)
    return _score_pcfg_live([surface]).get(surface)


_berkeley_available = os.path.isfile(BERKELEY_JAR) and os.path.isfile(BERKELEY_GRAMMAR)

def _score_pcfg_live(sentences: list[str]) -> dict[str, float]:
    """Run Berkeley Parser on a batch of sentences, return {sentence: log_prob}.
    Sentences not parseable are omitted from the result."""
    if not _berkeley_available or not sentences:
        return {}
    inp = "\n".join(sentences) + "\n"
    try:
        res = subprocess.run(
            ["java", "-Xmx4g", "-jar", BERKELEY_JAR,
             "-gr", BERKELEY_GRAMMAR, "-sentence_likelihood"],
            input=inp,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
        )
    except Exception:
        return {}
    scores = {}
    lines = [l for l in res.stdout.splitlines() if l.strip()]
    for sent, line in zip(sentences, lines):
        try:
            log_prob = float(line.split("\t")[0])
            if log_prob > -1e10:          # parser returns -inf for unparseable
                scores[sent] = round(log_prob, 2)
        except (ValueError, IndexError):
            pass
    return scores


# ── Rejection reasons helper ──────────────────────────────────

def _get_rejection_reasons(tokens):
    reasons = []
    root = next((t for t in tokens if t["head"] == 0), None)
    if not tokens:
        return ["could not parse sentence"]
    if root and root["upos"] not in {"VERB", "AUX"}:
        reasons.append("root is not a verb/auxiliary")
    if has_negative_marker(tokens):
        reasons.append("contains negative marker")
    if not is_declarative(tokens):
        reasons.append("appears to be a question")
    if not is_projective(tokens):
        reasons.append("non-projective dependency tree")
    if root:
        root_deps = [t for t in tokens if t["head"] == root["id"]]
        if not any(t["deprel"] in SUBJECT_RELS for t in root_deps):
            reasons.append("no subject attached to main verb")
        if not any(t["deprel"] in OBJECT_RELS for t in root_deps):
            reasons.append("no object attached to main verb (for fronted objects, add को)")
        preverbal = [t for t in root_deps if t["id"] < root["id"] and t["deprel"] != "punct"]
        if len(preverbal) < 2:
            reasons.append("fewer than 2 preverbal phrases")
    return reasons or ["failed treebank filter"]


# ── Variant type classifier ───────────────────────────────────

def _get_variant_type(tokens, order):
    """Classify variant order: SDOV, SIOV, other, or SOV_variant."""
    ref_construction = get_construction_type(tokens)
    if ref_construction not in ("DOSV", "IOSV"):
        return "SOV_variant"
    root = next((t for t in tokens if t["head"] == 0), None)
    if root is None:
        return "other"
    root_id = root["id"]
    subj = next((t for t in tokens if t["deprel"] in SUBJECT_RELS and t["head"] == root_id), None)
    if ref_construction == "DOSV":
        obj = next((t for t in tokens if t["deprel"] in OBJECT_RELS
                    and t["head"] == root_id and t["deprel"] not in {"iobj"}), None)
    else:
        obj = next((t for t in tokens if t["deprel"] == "iobj" and t["head"] == root_id), None)
        if obj is None:
            obj = next((t for t in tokens if t["deprel"] in OBJECT_RELS and t["head"] == root_id), None)
    if subj is None or obj is None:
        return "other"
    pos = {tok_id: i for i, tok_id in enumerate(order)}
    subj_before_obj = pos.get(subj["id"], 0) < pos.get(obj["id"], 0)
    if ref_construction == "DOSV":
        return "SDOV" if subj_before_obj else "other"
    return "SIOV" if subj_before_obj else "other"


# ── Batch upload job store ────────────────────────────────────

_batch_jobs: dict = {}   # job_id -> {"status", "queue", "files", "summary"}


def _batch_job_sync(sentences: list, loop, queue: asyncio.Queue):
    """Blocking function: full pipeline for uploaded sentences. Runs in thread pool."""

    def push(event: dict):
        asyncio.run_coroutine_threadsafe(queue.put(event), loop)

    total = len(sentences)
    push({"type": "step", "step": "parsing", "n": 0, "total": total,
          "msg": f"Parsing {total} sentences with Stanza..."})

    # 1. Parse
    parses = []
    for i, sent in enumerate(sentences):
        doc = nlp(sent)
        parses.append(stanza_to_tokens(doc))
        push({"type": "progress", "step": "parsing", "n": i + 1, "total": total})

    # 2. Filter
    push({"type": "step", "step": "filtering", "n": 0, "total": total,
          "msg": "Applying treebank filters..."})
    passed, rejected = [], []
    for i, (sent, tokens) in enumerate(zip(sentences, parses)):
        if is_valid_treebank_sentence(tokens):
            passed.append((i, sent, tokens))
        else:
            rejected.append((i, sent, _get_rejection_reasons(tokens)))

    push({"type": "filter_done", "passed": len(passed), "rejected": len(rejected)})

    if not passed:
        push({"type": "done", "summary": {"total": total, "passed": 0, "rejected": len(rejected), "pairs": 0}})
        return _build_output_files([], rejected, sentences, total)

    # 3. Generate variants
    push({"type": "step", "step": "variants", "n": 0, "total": len(passed),
          "msg": f"Generating variants for {len(passed)} sentences..."})
    sentence_data = []
    for i, (orig_idx, sent, tokens) in enumerate(passed):
        variants_raw = generate_variants_subtrees(tokens, max_variants=20)
        sentence_data.append((orig_idx, sent, tokens, variants_raw))
        push({"type": "progress", "step": "variants", "n": i + 1, "total": len(passed)})

    # 4. Batch PCFG — one JVM call for all novel sentences
    all_surfaces = []
    for _, _, tokens, variants_raw in sentence_data:
        all_surfaces.append(" ".join(t["word"] for t in tokens))
        all_surfaces.extend(v["sentence"] for v in variants_raw)
    unique_surfaces = list(dict.fromkeys(all_surfaces))
    need_live = [s for s in unique_surfaces
                 if s not in _pcfg_ref_lookup and s not in _pcfg_var_lookup]

    push({"type": "step", "step": "pcfg", "n": 0, "total": len(need_live),
          "msg": f"Scoring {len(need_live)} sentences with Berkeley Parser..."})
    live_scores = _score_pcfg_live(need_live) if need_live else {}
    push({"type": "progress", "step": "pcfg", "n": len(need_live), "total": len(need_live)})

    def get_pcfg(surface):
        val = _pcfg_ref_lookup.get(surface) or _pcfg_var_lookup.get(surface) \
              or live_scores.get(surface)
        return round(val, 2) if val is not None else None

    # 5. Score all features
    total_pairs = sum(len(v) for _, _, _, v in sentence_data)
    push({"type": "step", "step": "scoring", "n": 0, "total": total_pairs,
          "msg": f"Computing features for {total_pairs} reference-variant pairs..."})

    rows = []
    scored = 0
    for orig_idx, sent, tokens, variants_raw in sentence_data:
        ref_surface = " ".join(t["word"] for t in tokens)
        ctx = sentences[orig_idx - 1] if orig_idx > 0 else ""
        ctx_words = _context_word_set(ctx)

        adapted = copy.deepcopy(lstm_model)
        if ctx:
            _adapt_one_step(ctx, adapted, word2idx, device)

        ref_dl = compute_dl(tokens)
        ref_tri = sentence_trigram_surprisal(ref_surface, trigram_model)
        ref_lstm = sentence_lstm_surprisal(ref_surface, adapted, word2idx, device)
        ref_pcfg = get_pcfg(ref_surface)
        ref_is = _is_score_for_sentence(tokens, [t["id"] for t in tokens], ctx_words)
        ref_ctype = get_construction_type(tokens)

        for v in variants_raw:
            v_surface = v["sentence"]
            v_dl = remap_dl(tokens, v["order"])
            v_tri = sentence_trigram_surprisal(v_surface, trigram_model)
            v_lstm = sentence_lstm_surprisal(v_surface, adapted, word2idx, device)
            v_pcfg = get_pcfg(v_surface)
            v_is = _is_score_for_sentence(tokens, v["order"], ctx_words)
            v_type = _get_variant_type(tokens, v["order"])

            delta_pcfg = round(ref_pcfg - v_pcfg, 4) \
                if ref_pcfg is not None and v_pcfg is not None else None

            rows.append({
                "sentence_id":              f"user_{orig_idx + 1:04d}",
                "reference":                ref_surface,
                "variant":                  v_surface,
                "construction_type":        ref_ctype,
                "variant_type":             v_type,
                "delta_dl":                 ref_dl - v_dl,
                "delta_trigram":            round(ref_tri - v_tri, 4),
                "delta_adaptive":           round(ref_lstm - v_lstm, 4),
                "delta_berkeley_pcfg_dsps": delta_pcfg,
                "delta_is":                 ref_is - v_is,
                "berkeley_pcfg_reference_dsps": ref_pcfg,
                "berkeley_pcfg_variant_dsps":   v_pcfg,
            })
            scored += 1
            push({"type": "progress", "step": "scoring", "n": scored, "total": total_pairs})

    files = _build_output_files(rows, rejected, sentences, total)
    summary = {"total": total, "passed": len(passed), "rejected": len(rejected), "pairs": len(rows)}
    push({"type": "done", "summary": summary})
    return files


def _build_output_files(rows, rejected, sentences, total):
    # features.csv
    buf = io.StringIO()
    if rows:
        writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    features_csv = buf.getvalue()

    # passed.txt
    seen = set()
    passed_lines = ["sentence_id\tsentence\tconstruction_type"]
    for r in rows:
        sid = r["sentence_id"]
        if sid not in seen:
            seen.add(sid)
            passed_lines.append(f"{sid}\t{r['reference']}\t{r['construction_type']}")

    # rejected.txt
    rejected_lines = ["sentence_id\tsentence\treasons"]
    for orig_idx, sent, reasons in rejected:
        rejected_lines.append(f"user_{orig_idx + 1:04d}\t{sent}\t{'; '.join(reasons)}")

    # summary.txt
    from collections import Counter
    ctypes = Counter(r["construction_type"] for r in rows
                     if r["sentence_id"] not in {r2["sentence_id"] for r2 in rows
                                                  if rows.index(r2) < rows.index(r)})
    # simpler construction type count
    ctype_count: dict = {}
    for r in rows:
        sid = r["sentence_id"]
        ct = r["construction_type"]
        if sid not in ctype_count:
            ctype_count[sid] = ct
    ct_summary = Counter(ctype_count.values())

    passed_n = len(ctype_count)
    summary_lines = [
        f"Total sentences uploaded : {total}",
        f"Passed filtering         : {passed_n} ({100*passed_n/max(total,1):.1f}%)",
        f"Rejected                 : {len(rejected)} ({100*len(rejected)/max(total,1):.1f}%)",
        f"Total reference-variant pairs: {len(rows)}",
        "",
        "Construction types (passed sentences):",
    ] + [f"  {k}: {v}" for k, v in sorted(ct_summary.items())]

    if rejected:
        summary_lines += ["", "Rejection reasons:"]
        reason_counts: dict = {}
        for _, _, reasons in rejected:
            for r in reasons:
                reason_counts[r] = reason_counts.get(r, 0) + 1
        summary_lines += [f"  {k}: {v}" for k, v in sorted(reason_counts.items(), key=lambda x: -x[1])]

    return {
        "features.csv":  features_csv,
        "passed.txt":    "\n".join(passed_lines),
        "rejected.txt":  "\n".join(rejected_lines),
        "summary.txt":   "\n".join(summary_lines),
    }


async def _run_batch_job(job_id: str, sentences: list):
    loop = asyncio.get_running_loop()
    queue = _batch_jobs[job_id]["queue"]
    try:
        files = await loop.run_in_executor(
            None, functools.partial(_batch_job_sync, sentences, loop, queue)
        )
        _batch_jobs[job_id]["files"]  = files
        _batch_jobs[job_id]["status"] = "done"
    except Exception as exc:
        asyncio.run_coroutine_threadsafe(
            queue.put({"type": "error", "msg": str(exc)}), loop
        )
        _batch_jobs[job_id]["status"] = "error"


def _analyze_sentence(sentence_text, max_variants=20, context=""):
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
                reasons.append("no object attached to the main verb — for fronted objects try adding को (e.g. सेब को राम ने खाया)")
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
    ref_dl           = compute_dl(tokens)
    ref_construction = get_construction_type(tokens)

    # Adaptive LSTM: context defaults to the preceding corpus sentence when not given
    ctx = (context or "").strip()
    if not ctx:
        ctx = prev_sent_map.get(sentence_text, "")
    adapted_model = copy.deepcopy(lstm_model)
    if ctx:
        _adapt_one_step(ctx, adapted_model, word2idx, device)
    ref_lstm = sentence_lstm_surprisal(ref_surface, adapted_model, word2idx, device)

    # Batch PCFG: look up pre-computed scores; live-score any misses in one JVM call
    _var_surfaces = [v["sentence"] for v in variants_raw]
    _need_live = []
    if ref_surface not in _pcfg_ref_lookup:
        _need_live.append(ref_surface)
    for s in _var_surfaces:
        if s not in _pcfg_var_lookup:
            _need_live.append(s)
    _live = _score_pcfg_live(list(dict.fromkeys(_need_live))) if _need_live else {}

    def _get_pcfg(surface, is_ref=True):
        val = (_pcfg_ref_lookup if is_ref else _pcfg_var_lookup).get(surface) \
              or _live.get(surface)
        return round(val, 2) if val is not None else None

    ref_pcfg = _get_pcfg(ref_surface, is_ref=True)

    arcs = [
        {"id": t["id"], "word": t["word"], "upos": t["upos"],
         "head": t["head"], "deprel": t["deprel"]}
        for t in tokens
    ]

    ref_order    = [t["id"] for t in tokens]
    variants_out = []
    for v in variants_raw:
        tri    = sentence_trigram_surprisal(v["sentence"], trigram_model)
        lst    = sentence_lstm_surprisal(v["sentence"], adapted_model, word2idx, device)
        dl_v   = remap_dl(tokens, v["order"])
        pcfg_v = _get_pcfg(v["sentence"], is_ref=False)
        ctype  = get_variant_construction(tokens, v["order"])
        arc_ch = compute_arc_changes(tokens, v["order"])
        moved_ids = {
            tok_id for i, tok_id in enumerate(v["order"])
            if tok_id != ref_order[i]
        }
        variants_out.append({
            "sentence":    v["sentence"],
            "trigram":     round(tri, 2),
            "lstm":        round(lst, 2),
            "dl":          dl_v,
            "pcfg":        pcfg_v,
            "construction": ctype,
            "order":       v["order"],
            "moved_ids":   list(moved_ids),
            "arc_changes": arc_ch,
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
            "lstm":         round(ref_lstm, 2),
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


@app.get("/conllu")
async def conllu(sentence: str = ""):
    sentence = sentence.strip()
    if not sentence:
        return PlainTextResponse("# error: empty sentence\n", status_code=400)
    loop = asyncio.get_running_loop()
    doc = await loop.run_in_executor(None, functools.partial(nlp, sentence))
    buf = io.StringIO()
    _StanzaCoNLL.write_doc2conll(doc, buf)
    return PlainTextResponse(buf.getvalue(), media_type="text/plain; charset=utf-8")


@app.post("/analyze")
async def analyze(req: AnalyzeRequest):
    loop = asyncio.get_running_loop()
    fn = functools.partial(_analyze_sentence, req.sentence, req.max_variants, req.context)
    result, status = await loop.run_in_executor(None, fn)
    return JSONResponse(content=result, status_code=status)


@app.post("/batch")
async def batch(req: BatchRequest):
    if not isinstance(req.sentences, list):
        return JSONResponse(content={"error": "sentences must be a list"}, status_code=400)
    loop = asyncio.get_running_loop()
    out = await loop.run_in_executor(None, _process_batch, req.sentences)
    return JSONResponse(content=out, status_code=200)


@app.post("/batch/upload")
async def batch_upload(file: UploadFile = File(...)):
    raw = await file.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return JSONResponse({"error": "File must be UTF-8 encoded."}, status_code=400)
    sentences = [l.strip() for l in text.splitlines() if l.strip()]
    if not sentences:
        return JSONResponse({"error": "File is empty."}, status_code=400)
    if len(sentences) > 500:
        return JSONResponse({"error": "Maximum 500 sentences per upload."}, status_code=400)

    # Full UUID — 128 bits of randomness, not guessable by concurrent users
    job_id = str(uuid.uuid4())

    # Evict oldest job if store is full (prevent unbounded memory growth)
    _MAX_JOBS = 50
    if len(_batch_jobs) >= _MAX_JOBS:
        oldest = next(iter(_batch_jobs))
        del _batch_jobs[oldest]

    _batch_jobs[job_id] = {"status": "running", "queue": asyncio.Queue(), "files": {}}
    asyncio.create_task(_run_batch_job(job_id, sentences))
    return JSONResponse({"job_id": job_id, "n_sentences": len(sentences)})


@app.get("/batch/stream/{job_id}")
async def batch_stream(job_id: str):
    if job_id not in _batch_jobs:
        return JSONResponse({"error": "Job not found."}, status_code=404)

    async def event_gen():
        q = _batch_jobs[job_id]["queue"]
        while True:
            event = await q.get()
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            if event.get("type") in ("done", "error"):
                break

    return StreamingResponse(event_gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/batch/download/{job_id}/{filename}")
async def batch_download(job_id: str, filename: str):
    if job_id not in _batch_jobs:
        return JSONResponse({"error": "Job not found."}, status_code=404)
    files = _batch_jobs[job_id].get("files", {})
    if filename not in files:
        return JSONResponse({"error": "File not ready or not found."}, status_code=404)
    mime = "text/csv" if filename.endswith(".csv") else "text/plain"
    return PlainTextResponse(
        files[filename],
        media_type=f"{mime}; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# Mount static files last so API routes take priority
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")


# ── Entry point ───────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Hindi Word Order Explorer")
    print("  Open: http://localhost:5001")
    print("  API docs: http://localhost:5001/docs")
    print("=" * 60 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=5001, reload=False)
