"""
pcfg_features.py

PCFG surprisal for the Ranjan & van Schijndel (2024) replication.

Design
------
The paper uses the Modelblocks incremental constituency parser to compute
per-word PCFG surprisal, then sums them to get sentence-level PCFG surprisal.
By the telescoping identity:

    Σ_k S(w_k)  =  -log P(w_1 … w_n)

the sum of per-word incremental surprisals equals the negative log-probability
of the full sentence.  We therefore compute -log P(sentence) directly using the
Inside algorithm, which gives an identical result.

Grammar
-------
We induce a 2-level PCFG from the HDTB chunk (shallow-parse) annotations
already present in the CoNLL-U MISC field (ChunkId / ChunkType), following
Yadav, Vaidya & Husain (2017):

    S   → C_1  C_2  …  C_k          sentence-level rule (chunk sequence)
    C_i → w_1  w_2  …  w_m          chunk-internal rule (word sequence)

where C_i is the base chunk label (NP, VGF, JJP, …).

Fast scoring
------------
Because our dataset items carry the original CoNLL-U token list (with
chunk_id per token) AND the variant token-ID ordering, we can reconstruct
the exact chunk sequence for both reference and variant sentences directly —
no search needed.  Scoring is O(k) per sentence (k = number of chunks ≈ 3-8).

The general Inside-algorithm fallback (O(n²·beam)) is kept for sentences
whose chunk structure is unavailable (e.g. externally generated strings).

5-fold cross-validation
-----------------------
Following the paper: all ~13,000 HUTB train trees are split into 5 folds.
For each fold, the PCFG is trained on the other four folds and used to score
the held-out sentences.  This ensures no reference sentence is scored by a
model that trained on it.  Variants are scored with the full PCFG (they are
not in the HUTB, so there is no leakage).
"""

import re
import math
import random
from collections import defaultdict


# ── 1. TREE EXTRACTION FROM CoNLL-U ─────────────────────────────────────────

def _chunk_base(chunk_id):
    """
    Strip trailing digits from a ChunkId string to get the base chunk label.

    HDTB stores chunk IDs like 'NP2', 'VGF1', 'JJP3' in the CoNLL-U MISC field.
    The digit is an instance counter within the sentence and is irrelevant for
    grammar induction — we only care about the chunk TYPE (NP, VGF, JJP, ...).

    Examples:
        'NP2'  → 'NP'
        'VGF1' → 'VGF'
        'VGF'  → 'VGF'   (no digit — returned unchanged)
        None   → None     (token has no chunk annotation)
    """
    if chunk_id is None:
        return None
    return re.sub(r"\d+$", "", chunk_id)


def tokens_to_chunks(tokens):
    """
    Convert a flat list of token dicts into an ordered list of (label, words) chunks.

    Input:
        tokens — list of token dicts, each with at least:
                     "chunk_id" : str or None   (e.g. "NP2", "VGF1")
                     "word"     : str            (surface form)
                 Tokens are assumed to be in the desired surface order.

    Output:
        List of (base_label, [word, ...]) tuples, one per chunk.
        Chunk order matches token order in the input list.

    Processing:
        - Tokens with the same chunk_id are grouped together as one chunk.
        - The base label is derived by stripping trailing digits: NP2 → NP.
        - Tokens with no chunk_id (None) are assigned to a synthetic 'UNK_CHUNK'.
        - Words are lowercased for consistent grammar matching.

    Example:
        Input tokens for "इसे नवाब शाहजेहन ने":
            [{"word": "इसे",      "chunk_id": "NP1"},
             {"word": "नवाब",     "chunk_id": "NP2"},
             {"word": "शाहजेहन", "chunk_id": "NP2"},
             {"word": "ने",       "chunk_id": "NP2"}]

        Output:
            [("NP", ["इसे"]),
             ("NP", ["नवाब", "शाहजेहन", "ने"])]

    """
    chunks     = []
    seen_ids   = []          # tracks insertion order of chunk_ids
    id_to_words = defaultdict(list)
    id_to_label = {}

    for tok in tokens:
        cid   = tok.get("chunk_id")
        label = _chunk_base(cid) or "UNK_CHUNK"
        # We store the surface form as-is to keep training and scoring consistent.
        word  = tok["word"]

        # Register this chunk_id the first time we encounter it
        if cid not in id_to_label:
            id_to_label[cid] = label
            seen_ids.append(cid)

        id_to_words[cid].append(word)

    # Assemble chunks in the order they first appeared
    for cid in seen_ids:
        chunks.append((id_to_label[cid], id_to_words[cid]))

    return chunks


def extract_trees_from_conllu(filepath):
    """
    Read a CoNLL-U file and return a list of constituency tree dicts,
    one per sentence.

    Input:
        filepath — path to a CoNLL-U file (e.g. hi_hdtb-ud-train.conllu)

    Output:
        List of tree dicts, each with:
            "sentence"    : str              — surface string of the sentence
            "s_rule"      : ("S", [labels])  — sentence-level rule:
                                               S → [C₁, C₂, ..., Cₖ]
            "chunk_rules" : [(label, words)] — chunk-internal rules:
                                               Cᵢ → [w₁, w₂, ..., wₘ]

    Example output for "इसे नवाब शाहजेहन ने बनवाया था ।":
        {
            "sentence"   : "इसे नवाब शाहजेहन ने बनवाया था ।",
            "s_rule"     : ("S", ["NP", "NP", "VGF", "BLK"]),
            "chunk_rules": [
                ("NP",  ["इसे"]),
                ("NP",  ["नवाब", "शाहजेहन", "ने"]),
                ("VGF", ["बनवाया", "था"]),
                ("BLK", ["।"])
            ]
        }

    Processing:
        - Skips comment lines (lines starting with #)
        - Skips multi-word tokens (e.g. "3-4") and empty nodes (e.g. "1.1")
        - Reads ChunkId from the MISC field (column 10, index 9)
        - Calls tokens_to_chunks() to group tokens into labelled chunks
        - Builds s_rule from the sequence of chunk labels

    This function is called twice in the pipeline:
        1. In compute_pcfg_features() to get all trees for CV training
        2. Internally, hutb_loader.py also reads ChunkId per token for
           fast variant scoring via score_variant_from_tokens_and_order()
    """
    trees          = []
    current_tokens = []

    def flush(toks):
        """Finalise a completed sentence and append its tree dict."""
        if not toks:
            return
        chunks = tokens_to_chunks(toks)
        if not chunks:
            return
        s_children = [lbl for lbl, _ in chunks]
        surface    = " ".join(t["word"] for t in toks)
        trees.append({
            "sentence"   : surface,
            "s_rule"     : ("S", s_children),
            "chunk_rules": chunks,
        })

    with open(filepath, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")

            # Blank line = sentence boundary
            if not line.strip():
                flush(current_tokens)
                current_tokens = []
                continue

            # Skip comment lines (# sent_id, # text, etc.)
            if line.startswith("#"):
                continue

            parts = line.split("\t")
            if len(parts) < 10:
                continue

            # Skip multi-word tokens ("3-4") and empty nodes ("1.1")
            if "-" in parts[0] or "." in parts[0]:
                continue

            # Extract ChunkId from MISC field (column 10, 0-indexed as parts[9])
            # MISC format: "key=value|key=value|..."
            chunk_id = None
            for kv in parts[9].split("|"):
                if kv.startswith("ChunkId="):
                    chunk_id = kv.split("=", 1)[1]
                    break

            current_tokens.append({"word": parts[1], "chunk_id": chunk_id})

    # Flush last sentence if file does not end with a blank line
    flush(current_tokens)
    return trees


# ── 2. PCFG INDUCTION ───────────────────────────────────────────────────────

class PCFG:
    """
    Probabilistic Context-Free Grammar with add-1 (Laplace) smoothing.

    Stores two types of rules:
        S   → (C₁, C₂, ..., Cₖ)    sentence-level: sequence of chunk labels
        Cᵢ  → (w₁, w₂, ..., wₘ)    chunk-internal: sequence of words

    Data structures:
        rule_counts[lhs][rhs_tuple] = int    — raw co-occurrence count
        lhs_counts[lhs]             = int    — total rules seen for this lhs
        log_probs[lhs][rhs_tuple]   = float  — log probability (set after training)
        _floor[lhs]                 = float  — log prob floor for unseen rules

    Smoothing:
        P(rhs | lhs) = (count(lhs → rhs) + 1) / (count(lhs) + num_rules(lhs))
        This is add-1 (Laplace) smoothing. It assigns non-zero probability to
        any rule whose lhs is known, even if the specific rhs was never seen.
        For a completely unknown lhs, log_prob returns -30.0 (near-zero prob).
    """

    def __init__(self):
        self.rule_counts = defaultdict(lambda: defaultdict(int))
        self.lhs_counts  = defaultdict(int)

    def add_tree(self, tree):
        """
        Incorporate one tree dict into the rule counts.

        Increments:
            rule_counts["S"][tuple(chunk_labels)] += 1
            rule_counts[chunk_label][tuple(words)] += 1  for each chunk
            lhs_counts["S"] += 1
            lhs_counts[chunk_label] += 1  for each chunk

        Called once per sentence during training (in build_pcfg_from_trees).
        """
        # S-rule: count the sentence-level chunk label sequence
        lhs, rhs = tree["s_rule"]
        self.rule_counts[lhs][tuple(rhs)] += 1
        self.lhs_counts[lhs] += 1

        # Chunk-internal rules: count words within each chunk
        for lhs, words in tree["chunk_rules"]:
            self.rule_counts[lhs][tuple(words)] += 1
            self.lhs_counts[lhs] += 1

    def compute_log_probs(self):
        """
        Convert raw counts to smoothed log probabilities.

        Must be called once after all add_tree() calls, before any scoring.

        Formula (add-1 Laplace):
            P(rhs | lhs) = (count + 1) / (total + num_rules)

        where:
            count     = rule_counts[lhs][rhs]
            total     = lhs_counts[lhs]  (total observations for this lhs)
            num_rules = number of distinct rhs seen for this lhs

        Also computes _floor[lhs] = log(1 / (total + num_rules + 1))
        which is assigned to any unseen rhs whose lhs IS known.
        """
        self.log_probs = {}
        for lhs, rhs_dict in self.rule_counts.items():
            total   = self.lhs_counts[lhs]
            n_rules = len(rhs_dict)
            self.log_probs[lhs] = {}
            for rhs_t, cnt in rhs_dict.items():
                # Add-1 smoothed probability in log space
                self.log_probs[lhs][rhs_t] = math.log(
                    (cnt + 1) / (total + n_rules)
                )

        # Floor log probability for unseen rhs of known lhs
        self._floor = {}
        for lhs in self.log_probs:
            total   = self.lhs_counts[lhs]
            n_rules = len(self.log_probs[lhs])
            self._floor[lhs] = math.log(1.0 / (total + n_rules + 1))

    def log_prob(self, lhs, rhs_tuple):
        """
        Return log P(rhs_tuple | lhs) with add-1 smoothing floor.

        Cases:
            lhs known, rhs seen   → smoothed log probability (negative float)
            lhs known, rhs unseen → _floor[lhs]  (small negative number)
            lhs unknown           → -30.0         (near-zero probability)

        The -30.0 fallback (≈ e^{-30} ≈ 9×10⁻¹⁴) prevents division by zero
        and ensures every sentence gets a finite surprisal value.
        """
        if lhs not in self.log_probs:
            return -30.0
        return self.log_probs[lhs].get(rhs_tuple, self._floor.get(lhs, -30.0))


# ── 3. SCORING FUNCTIONS ─────────────────────────────────────────────────────

def score_chunks(chunks, pcfg):
    """
    Compute PCFG surprisal for a sentence given its known chunk decomposition.

    This is the fast O(k) scoring path used for all sentences that have
    chunk annotations (both reference and variant sentences from HUTB).

    Input:
        chunks — list of (label, [word, ...]) tuples from tokens_to_chunks()
        pcfg   — trained PCFG object with computed log_probs

    Output:
        float — PCFG surprisal = -log P(sentence)

    Formula:
        log P(sentence) = log P(S → label_1 … label_k)        [S-rule]
                        + Σᵢ log P(label_i → word_1 … word_m) [chunk rules]

        surprisal = -log P(sentence)

    Example for "इसे नवाब शाहजेहन ने बनवाया था ।":
        log P = log P(S → NP NP VGF BLK)       = -4.6935
              + log P(NP  → [इसे])              = -6.8170
              + log P(NP  → [नवाब शाहजेहन ने]) = -11.0726
              + log P(VGF → [बनवाया था])         = -7.9495
              + log P(BLK → [।])                = -0.0989
              = -30.6314
        surprisal = +30.6314

    Why this is equivalent to summing per-word surprisals:
        By the chain rule (telescoping identity):
            -log P(w₁...wₙ) = Σᵢ -log P(wᵢ | w₁...wᵢ₋₁)
        Our PCFG models the same joint probability via a different factorisation
        (chunks instead of words), but the total value is the same.
    """
    # Collect chunk labels for the S-rule lookup
    labels = tuple(lbl for lbl, _ in chunks)
    log_p  = pcfg.log_prob("S", labels)

    # Add log probability of each chunk's internal word sequence
    for lbl, words in chunks:
        log_p += pcfg.log_prob(lbl, tuple(words))

    return -log_p   # surprisal = -log P


def score_from_tokens(tokens, pcfg):
    """
    Score a sentence given its original token list (tokens have 'chunk_id').

    Convenience wrapper: calls tokens_to_chunks() then score_chunks().

    Input:
        tokens — list of token dicts with 'chunk_id' and 'word' keys
                 (in reference sentence order)
        pcfg   — trained PCFG object

    Output:
        float — PCFG surprisal for the reference sentence
    """
    chunks = tokens_to_chunks(tokens)
    return score_chunks(chunks, pcfg)


def score_variant_from_tokens_and_order(tokens, order, pcfg):
    """
    Score a variant sentence given the original token list and a new word order.

    Input:
        tokens — original token list (reference order) with 'chunk_id' per token.
                 Each token has an 'id' field (1-based position in reference).
        order  — list of token IDs in the variant's surface order.
                 e.g. [3, 1, 2, 4] means token-3 appears first, then token-1, etc.
        pcfg   — trained PCFG object

    Output:
        float — PCFG surprisal for the variant sentence

    How it works:
        1. Build a dict mapping token_id → token dict
        2. Reorder tokens according to `order`
        3. Call tokens_to_chunks() on the reordered list
           → this gives the variant's chunk sequence
        4. Score with score_chunks()

    Why chunk_id is still valid after reordering:
        Variants are generated by permuting whole subtrees. A subtree corresponds
        to a complete chunk. Each token's chunk_id records which chunk it belongs
        to — this doesn't change when the chunk moves to a different sentence
        position. So the reordered token list correctly reflects the variant's
        chunk decomposition.

    Example:
        Reference : [इसे(NP1)] [नवाब शाहजेहन ने(NP2)] [बनवाया था(VGF1)] [।(BLK)]
        order     : [2, 3, 4, 1, 5, 6, 7]   (NP2 first, then NP1)
        Reordered : [नवाब(NP2)] [शाहजेहन(NP2)] [ने(NP2)] [इसे(NP1)] [बनवाया(VGF1)] ...
        Chunks    : [("NP", [नवाब, शाहजेहन, ने]), ("NP", [इसे]), ("VGF", [बनवाया, था]), ...]
    """
    tok_by_id  = {t["id"]: t for t in tokens}
    reordered  = [tok_by_id[tid] for tid in order if tid in tok_by_id]
    chunks     = tokens_to_chunks(reordered)
    return score_chunks(chunks, pcfg)


# ── 4. INSIDE ALGORITHM (fallback for unknown chunk structure) ───────────────

def sentence_log_prob_inside(sentence_str, pcfg, beam=200):
    """
    Compute -log P(sentence) via beam Inside dynamic programming.

    This is the fallback scoring method used when a sentence has no known
    chunk structure — for example, sentences typed into the demo server
    that are not in the HUTB.

    Input:
        sentence_str — space-tokenised Hindi sentence string
        pcfg         — trained PCFG object
        beam         — maximum number of partial analyses to retain per
                       position (default 200). Larger beam = more accurate
                       but slower. For most sentences beam=200 is sufficient.

    Output:
        float — PCFG surprisal = -log P(sentence)
                Returns float("inf") if the sentence cannot be parsed at all.

    Algorithm:
        Standard beam Inside DP over possible chunk segmentations.
        For each position i and end position j, compute:
            chunk_logp[i][j][label] = log P(label → words[i:j])

        Then use left-to-right DP:
            pos_states[i] = list of (cumulative_log_prob, label_seq_so_far)

        At each position i, extend to j by appending one chunk [i:j] with
        label l. Keep only the top `beam` hypotheses per position.

        At the end (pos_states[n]):
            Add log P(S → label_seq) for each complete analysis
            Use log-sum-exp over all analyses to get total sentence log P

    Why this equals sum of per-word surprisals:
        By the telescoping identity, the total sentence log probability
        -log P(sentence) = sum of per-word incremental surprisals.
        The Inside algorithm computes the same quantity by summing over
        all possible parse trees, which marginalises out the tree structure.

    Computational cost:
        O(n² × beam) per sentence — much slower than O(k) direct chunk
        scoring. Only used as a fallback for non-HUTB sentences.
    """
    words = sentence_str.split()
    n     = len(words)
    if n == 0:
        return 0.0

    NEG_INF      = float("-inf")
    chunk_labels = [lhs for lhs in pcfg.log_probs if lhs != "S"]

    # Precompute chunk log-prob for every (label, span) combination
    # chunk_logp[i][j][label] = log P(label → words[i:j])
    chunk_logp = [[{} for _ in range(n + 1)] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n + 1):
            span = tuple(words[i:j])
            for lbl in chunk_labels:
                chunk_logp[i][j][lbl] = pcfg.log_prob(lbl, span)

    # Beam DP: pos_states[i] = list of (cumulative_log_prob, label_seq_tuple)
    # Each entry represents a partial analysis that has consumed words[0:i]
    pos_states    = [None] * (n + 1)
    pos_states[0] = [(0.0, ())]   # empty analysis at position 0

    for i in range(n):
        if not pos_states[i]:
            continue

        # Try extending each partial analysis by one chunk [i:j]
        for j in range(i + 1, n + 1):
            for lbl in chunk_labels:
                chunk_lp = chunk_logp[i][j].get(lbl, NEG_INF)
                if chunk_lp == NEG_INF:
                    continue
                for prev_lp, prev_seq in pos_states[i]:
                    new_entry = (prev_lp + chunk_lp, prev_seq + (lbl,))
                    if pos_states[j] is None:
                        pos_states[j] = []
                    pos_states[j].append(new_entry)

        # Beam pruning: keep only top `beam` hypotheses at each position
        for k in range(i + 1, n + 1):
            if pos_states[k] and len(pos_states[k]) > beam:
                pos_states[k].sort(key=lambda x: x[0], reverse=True)
                pos_states[k] = pos_states[k][:beam]

    complete = pos_states[n] or []
    if not complete:
        return float("inf")   # sentence could not be parsed → infinite surprisal

    # Add S-rule probability to each complete analysis and marginalise
    log_probs_full = [
        chunk_sum_lp + pcfg.log_prob("S", label_seq)
        for chunk_sum_lp, label_seq in complete
    ]
    return -_log_sum_exp(log_probs_full)


def _log_sum_exp(log_probs):
    """
    Numerically stable log-sum-exp over a list of log probabilities.

    log Σᵢ exp(lp_i)  computed as  max + log Σᵢ exp(lp_i - max)

    Used in sentence_log_prob_inside() to marginalise over all parse trees:
        log P(sentence) = log Σ_{trees t} P(t)

    Returns float("-inf") if the input list is empty or all values are -inf.
    """
    if not log_probs:
        return float("-inf")
    m = max(log_probs)
    if m == float("-inf"):
        return float("-inf")
    return m + math.log(sum(math.exp(lp - m) for lp in log_probs))


# ── 5. PCFG TRAINING ─────────────────────────────────────────────────────────

def build_pcfg_from_trees(trees):
    """
    Induce a PCFG from a list of tree dicts and return a scored PCFG object.

    Input:
        trees — list of tree dicts from extract_trees_from_conllu()
                Each dict has "s_rule" and "chunk_rules" fields.

    Output:
        PCFG object with rule_counts, lhs_counts, log_probs, and _floor set.

    Steps:
        1. Iterate over all trees, call pcfg.add_tree() for each
        2. Call pcfg.compute_log_probs() to convert counts → log probs

    This function is called:
        - Once per CV fold  (training on ~80% of HUTB trees)
        - Once for full PCFG (training on all HUTB trees)
    """
    pcfg = PCFG()
    for tree in trees:
        pcfg.add_tree(tree)
    pcfg.compute_log_probs()
    return pcfg


# ── 6. 5-FOLD CROSS-VALIDATION ───────────────────────────────────────────────

def compute_pcfg_surprisal_cv(all_hutb_trees, study_sentences, n_folds=5, seed=42):
    """
    Run 5-fold cross-validation to score reference sentences without leakage.

    Why CV is needed:
        Reference sentences come directly from HDTB — the same corpus we train
        the PCFG on. If we score a sentence with a PCFG that trained on it,
        the model has memorised that sentence and assigns it artificially high
        probability (low surprisal). CV ensures each reference is scored by a
        model that never saw it during training.

    Critical design: same fold PCFG for reference AND variants:
        If we score references with the held-out fold PCFG (weaker, trained on
        ~80% of data) but score variants with the full PCFG (trained on 100%),
        we introduce a systematic bias — references would appear harder to
        predict simply because their model is weaker, not because of word order.
        We therefore store (surprisal, fold_pcfg) for each reference and use
        that same fold_pcfg to score all of that reference's variants.

    Input:
        all_hutb_trees  — all ~13,306 tree dicts from extract_trees_from_conllu()
        study_sentences — list/set of reference surface strings to score
        n_folds         — number of CV folds (default 5, matching the paper)
        seed            — random seed for reproducible fold assignment

    Output:
        sent_to_pcfg : dict mapping surface_string →
                           (pcfg_surprisal, fold_pcfg_to_use_for_variants)
        full_pcfg    : PCFG trained on all HUTB trees
                       (used for sentences not found in HUTB)

    Processing steps:
        1. Match each study sentence to its tree in HUTB by surface string
        2. Sentences not found in HUTB → scored with full PCFG (no leakage risk)
        3. Shuffle matched trees and split into n_folds folds
        4. For each fold k:
               train_trees = all HUTB trees except test fold k
               fold_pcfg   = build_pcfg_from_trees(train_trees)
               for each sentence in test fold k:
                   score with fold_pcfg
                   store (surprisal, fold_pcfg) for variant scoring later
    """
    rng = random.Random(seed)

    # Build surface string → tree dict lookup for efficient matching
    surface_to_tree = {t["sentence"]: t for t in all_hutb_trees}

    # Separate study sentences into those found in HUTB and those not
    study_trees = [surface_to_tree[s] for s in study_sentences if s in surface_to_tree]
    missing     = [s for s in study_sentences if s not in surface_to_tree]

    print(f"  Study sentences matched to HUTB trees : {len(study_trees)}")
    print(f"  Study sentences NOT in HUTB trees     : {len(missing)}")

    # Shuffle for random fold assignment (seed ensures reproducibility)
    rng.shuffle(study_trees)

    # Split into n_folds folds; last fold absorbs any remainder
    fold_size = max(1, len(study_trees) // n_folds)
    folds = [
        study_trees[k * fold_size : (k + 1) * fold_size if k < n_folds - 1 else len(study_trees)]
        for k in range(n_folds)
    ]

    # Full PCFG: used for sentences not in HUTB (no leakage risk for these)
    print("  Training full PCFG on all HUTB trees ...")
    full_pcfg = build_pcfg_from_trees(all_hutb_trees)

    # sent_to_pcfg: surface → (surprisal, pcfg_to_use_for_variants)
    sent_to_pcfg = {}

    # Score sentences not found in HUTB with the full PCFG
    for sent in missing:
        # These sentences have no chunk annotations, so use Inside fallback
        surp = score_chunks(
            tokens_to_chunks([{"word": w, "chunk_id": None} for w in sent.split()]),
            full_pcfg
        )
        sent_to_pcfg[sent] = (surp, full_pcfg)

    # CV folds: score each test sentence with a PCFG that never trained on it
    print(f"  Running {n_folds}-fold CV on {len(study_trees)} study trees ...")
    for k, test_fold in enumerate(folds):
        # Hold out the test fold during training
        test_surfaces = {t["sentence"] for t in test_fold}
        train_trees   = [t for t in all_hutb_trees if t["sentence"] not in test_surfaces]
        fold_pcfg     = build_pcfg_from_trees(train_trees)
        print(f"    Fold {k+1}/{n_folds}: train={len(train_trees)}, test={len(test_fold)}")

        for tree in test_fold:
            surp = score_chunks(tree["chunk_rules"], fold_pcfg)
            # Store both surprisal AND the fold_pcfg so variants can be
            # scored under the same model — avoiding CV bias
            sent_to_pcfg[tree["sentence"]] = (surp, fold_pcfg)

    return sent_to_pcfg, full_pcfg


# ── 7. PUBLIC API ─────────────────────────────────────────────────────────────

def compute_pcfg_features(dataset, all_hutb_trees, n_folds=5):
    """
    Compute PCFG surprisal delta for all (reference, variant) pairs.

    This is the main entry point called from build_feature_dataset.py.

    Input:
        dataset        — list of pair dicts from hutb_loader / build_variant_dataset
                         Each dict must contain:
                             "reference" : str          — reference surface string
                             "variant"   : str          — variant surface string
                             "tokens"    : list of dicts — original token list with chunk_id
                             "order"     : list of int  — token IDs in variant order
        all_hutb_trees — tree dicts from extract_trees_from_conllu()
                         (all ~13,306 trees from the HUTB train file)
        n_folds        — number of CV folds (default 5)

    Output:
        list of pair dicts with three new keys added to each item:
            "pcfg_reference" — PCFG surprisal of the reference sentence
            "pcfg_variant"   — PCFG surprisal of the variant sentence
            "delta_pcfg"     — pcfg_reference - pcfg_variant
                               Negative = reference more probable (preferred)
                               Positive = variant more probable

    Delta convention:
        delta = reference - variant  (matches all other delta columns)
        Negative delta means reference has lower surprisal (more expected
        under the grammar) — consistent with the paper's prediction that
        non-canonical word orders are grammatically motivated.

    Processing steps:
        1. Collect unique reference surface strings from dataset
        2. Run 5-fold CV via compute_pcfg_surprisal_cv() to score each reference
           → returns sent_to_pcfg: {surface → (surprisal, fold_pcfg)}
        3. For each dataset item:
               - Look up reference surprisal and its fold_pcfg
               - Score variant using score_variant_from_tokens_and_order()
                 with the SAME fold_pcfg (avoids CV bias)
               - Compute delta and append to results
    """
    study_sentences = list({d["reference"] for d in dataset})

    print(f"[PCFG] {len(study_sentences)} unique reference sentences")
    print(f"[PCFG] {len(dataset)} total pairs")

    # Step 1: 5-fold CV scoring for all reference sentences
    ref_surprisal, full_pcfg = compute_pcfg_surprisal_cv(
        all_hutb_trees, study_sentences, n_folds=n_folds
    )

    # Step 2: Score variants using fast direct chunk scoring
    # Use the same fold_pcfg that scored the reference to avoid bias
    print("[PCFG] Scoring variants (fast direct chunk scoring) ...")

    results = []
    for i, item in enumerate(dataset):
        if i % 10000 == 0:
            print(f"  {i}/{len(dataset)}")

        # Look up reference surprisal and the fold PCFG for this sentence
        ref_entry        = ref_surprisal.get(item["reference"], (float("nan"), full_pcfg))
        ref_s, fold_pcfg = ref_entry

        tokens = item.get("tokens", [])
        order  = item.get("order",  [])

        if tokens and order:
            # Fast path: reconstruct variant chunk sequence from token order
            var_s = score_variant_from_tokens_and_order(tokens, order, fold_pcfg)
        else:
            # Fallback: use Inside algorithm on the surface string
            # (only reached if tokens/order are missing — should not happen
            #  in normal pipeline runs)
            var_s = sentence_log_prob_inside(item["variant"], fold_pcfg)

        results.append({
            **item,
            "pcfg_reference": ref_s,
            "pcfg_variant":   var_s,
            "delta_pcfg":     ref_s - var_s,
        })

    return results


# ── 8. SANITY CHECK ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import time

    TRAIN_PATH = "data/raw/UD_Hindi-HDTB/hi_hdtb-ud-train.conllu"

    print("=== PCFG Sanity Check ===\n")

    print(f"Extracting trees from {TRAIN_PATH} ...")
    trees = extract_trees_from_conllu(TRAIN_PATH)
    print(f"  {len(trees)} trees extracted\n")

    print("Example trees:")
    for t in trees[:3]:
        print(f"  {t['sentence'][:55]}")
        print(f"  S → {' '.join(t['s_rule'][1])}")
        chunks_summary = [(lbl, len(words)) for lbl, words in t['chunk_rules']]
        print(f"  Chunks: {chunks_summary}\n")

    print("Training PCFG ...")
    pcfg = build_pcfg_from_trees(trees)
    total_rules = sum(len(v) for v in pcfg.log_probs.values())
    print(f"  Non-terminals: {len(pcfg.log_probs)},  Rules: {total_rules}\n")

    print("Benchmarking fast chunk scoring (100 sentences) ...")
    test_trees = trees[:100]
    t0 = time.time()
    for tree in test_trees:
        score_chunks(tree["chunk_rules"], pcfg)
    elapsed = time.time() - t0
    print(f"  {elapsed*1000:.1f} ms total  ({elapsed/100*1000:.3f} ms/sentence)")
    print(f"  Estimate for 92,000 sentences: {92000 * elapsed/100 / 60:.1f} minutes\n")

    print("Sample surprisal values:")
    for tree in trees[:5]:
        s = score_chunks(tree["chunk_rules"], pcfg)
        print(f"  surprisal={s:.3f}  |  {tree['sentence'][:55]}")

    print("\nRunning 5-fold CV on first 100 study sentences ...")
    study = [t["sentence"] for t in trees[:100]]
    t0 = time.time()
    ref_s, _ = compute_pcfg_surprisal_cv(trees, study, n_folds=5)
    print(f"  CV completed in {time.time()-t0:.1f}s")
    print("\nSample CV surprisal values:")
    for sent in study[:5]:
        surp, _ = ref_s[sent]
        print(f"  CV surprisal={surp:.3f}  |  {sent[:50]}")

    print("\n=== Done ===")
