"""
constituency_trees.py

Dependency-projected constituency trees from HDTB CoNLL-U data,
with a deep PCFG induced from those trees.

Background
----------
pcfg_features.py uses a flat 2-level grammar:

    S   → C_1 C_2 … C_k          (chunk label sequence)
    C_i → w_1 w_2 … w_m          (words within chunk)

This module projects the HDTB dependency structure into proper recursive
constituency trees:

    S     → root_chunk
    NP3   → NP2 NP NN NN VGF BLK   (NP3 dominates modifiers + its own words)
    NP2   → FRAGP NN PSP            (NP2 dominates a modifier clause + head words)
    ...

giving a richer, multi-level PCFG that captures recursive phrase structure.

Projection algorithm
--------------------
Two annotation layers in the CoNLL-U MISC field make this possible:

    ChunkId   — groups tokens into shallow-parse chunks (NP, VGF, JJP, …)
    ChunkType — marks which token WITHIN each chunk is the syntactic HEAD

The chunk head token's dependency HEAD pointer (CoNLL-U column 7) identifies
which other token (and therefore which chunk) the current chunk attaches to.
This gives a complete inter-chunk dependency tree, which we convert to a
constituency tree by:

    1. Find the root chunk — whose head token has HEAD=0.
    2. For every other chunk, follow its head token's HEAD to find the
       parent chunk.
    3. Build each chunk's constituency node from:
           • its own tokens as pre-terminal children  (xpos, [word])
           • its child chunks as recursive sub-nodes
       sorted by leftmost surface position in the current token sequence.
    4. Wrap the root chunk in an S node.

PTB output
----------
tree_to_bracket() renders any tree as a Penn Treebank bracket string:

    (S (VGF (NP (PRP इसे)) (NP (NN नवाब) (NNP शाहजेहन) (PSP ने))
            (VM बनवाया) (VAUX था) (SYM ।)))

These strings are directly compatible with Modelblocks' .mrg input format.

Variant scoring
---------------
Variants reorder whole chunks but do not change word content.  Passing the
reordered token list to tokens_to_constituency_tree() automatically reflects
the variant's surface order in child sorting, while the inter-chunk attachment
structure (derived from dependency HEADs) stays the same.  Lexical log
probabilities therefore cancel in the delta, leaving only the structural
(phrasal) rules to differ.
"""

import re
import math
import random
from collections import defaultdict


# ── 1. CoNLL-U PARSING ────────────────────────────────────────────────────────

def _parse_misc(misc_str):
    """
    Extract key=value pairs from a CoNLL-U MISC field string.

    CoNLL-U MISC format: "Key1=Val1|Key2=Val2|..."
    We care about two keys:
        ChunkId   — e.g. 'NP', 'NP2', 'VGF1'
        ChunkType — 'head' or 'child'
    """
    out = {}
    if misc_str == '_':
        return out
    for kv in misc_str.split('|'):
        if '=' in kv:
            k, v = kv.split('=', 1)
            out[k] = v
    return out


def parse_conllu_sentences(filepath):
    """
    Read a CoNLL-U file and return sentences as lists of token dicts.

    Each token dict has:
        id         : int       — 1-based position in sentence
        word       : str       — surface form
        xpos       : str       — fine-grained POS tag (NN, NNP, VM, VAUX, PSP, …)
        head       : int       — dependency head token id (0 = sentence root)
        deprel     : str       — dependency relation (nsubj, obj, nmod, …)
        chunk_id   : str|None  — raw ChunkId from MISC (e.g. 'NP2', 'VGF1')
        chunk_type : str|None  — 'head' or 'child' (ChunkType from MISC)

    Multi-word tokens (e.g. "3-4") and empty nodes (e.g. "1.1") are skipped.
    """
    sentences = []
    current   = []

    def _flush(toks):
        if toks:
            sentences.append(toks)

    with open(filepath, encoding='utf-8') as fh:
        for line in fh:
            line = line.rstrip('\n')

            # Blank line = sentence boundary
            if not line.strip():
                _flush(current)
                current = []
                continue

            # Comment lines start with '#' (sent_id, text, etc.)
            if line.startswith('#'):
                continue

            parts = line.split('\t')
            if len(parts) < 10:
                continue

            # Skip multi-word tokens ("3-4") and empty nodes ("1.1")
            if '-' in parts[0] or '.' in parts[0]:
                continue

            misc = _parse_misc(parts[9])
            current.append({
                'id':         int(parts[0]),
                'word':       parts[1],
                # Use XPOS (fine-grained) as the pre-terminal label in the tree.
                # XPOS gives us NN, NNP, VM, VAUX, PSP etc. which are more
                # informative than the coarser UPOS (NOUN, VERB, ADP).
                'xpos':       parts[4] if parts[4] != '_' else 'X',
                'head':       int(parts[6]),
                'deprel':     parts[7],
                'chunk_id':   misc.get('ChunkId'),
                'chunk_type': misc.get('ChunkType'),
            })

    _flush(current)
    return sentences


# ── 2. CONSTITUENCY TREE PROJECTION ───────────────────────────────────────────

def _chunk_base(chunk_id):
    """
    Strip trailing digits from a ChunkId to get the base label.

    HDTB uses digits to make chunk IDs unique within a sentence:
        'NP2'  → 'NP'   (second noun phrase in the sentence)
        'VGF1' → 'VGF'  (first finite verb group)
        None   → 'UNK'  (token with no chunk annotation)
    """
    if chunk_id is None:
        return 'UNK'
    return re.sub(r'\d+$', '', chunk_id)


def _group_chunks(tokens):
    """
    Group tokens into chunks by ChunkId, preserving first-appearance order.

    Returns:
        chunks      : dict  cid → {'cid', 'label', 'tokens', 'head_tok'}
        chunk_order : list[cid]  in first-appearance order

    head_tok is the token with ChunkType='head' — it is the syntactic head
    of the chunk and its dependency HEAD pointer identifies the parent chunk.
    Falls back to the first token of the chunk if no explicit head is found
    (this is rare but possible in noisy annotations).
    """
    chunks      = {}
    chunk_order = []

    for tok in tokens:
        cid   = tok['chunk_id'] or '__UNK__'
        label = _chunk_base(tok['chunk_id'])

        if cid not in chunks:
            chunks[cid] = {'cid': cid, 'label': label, 'tokens': [], 'head_tok': None}
            chunk_order.append(cid)

        chunks[cid]['tokens'].append(tok)

        # The head token's HEAD field is what links this chunk to its parent
        if tok.get('chunk_type') == 'head':
            chunks[cid]['head_tok'] = tok

    # Fallback: no ChunkType=head token found → use first token as proxy head
    for cid in chunks:
        if chunks[cid]['head_tok'] is None:
            chunks[cid]['head_tok'] = chunks[cid]['tokens'][0]

    return chunks, chunk_order


def _inter_chunk_tree(chunks, chunk_order):
    """
    Derive the inter-chunk dependency tree from token-level HEAD pointers.

    Key insight: each chunk has exactly one designated head token (ChunkType=head).
    That token's dependency HEAD (CoNLL-U column 7) points to some token in
    another chunk — that other chunk becomes the PARENT of the current chunk.
    The chunk whose head token has HEAD=0 is the sentence root.

    Self-loops (head token depending on another token in the SAME chunk) are
    ignored; that chunk is treated as an additional root candidate instead.

    Returns:
        chunk_children : dict  cid → [child_cid, …]  (children in attachment order)
        root_cid       : the root chunk's id
    """
    # Build a reverse map: token_id → which chunk it belongs to
    tok_to_cid = {
        tok['id']: cid
        for cid, chunk in chunks.items()
        for tok in chunk['tokens']
    }

    chunk_children = {cid: [] for cid in chunks}
    root_cid       = None

    for cid, chunk in chunks.items():
        head_tok      = chunk['head_tok']
        parent_tok_id = head_tok['head']   # 0 means this token is the sentence root

        if parent_tok_id == 0:
            # This chunk contains the sentence root → it is the root chunk
            root_cid = cid
        else:
            parent_cid = tok_to_cid.get(parent_tok_id)
            if parent_cid and parent_cid != cid:
                # Valid parent in a different chunk
                chunk_children[parent_cid].append(cid)
            elif root_cid is None:
                # Dangling pointer (token depends on something outside our chunks)
                # or self-loop → treat as root candidate
                root_cid = cid

    # Last-resort fallback: if no root was identified, use the first chunk
    if root_cid is None:
        root_cid = chunk_order[0]

    return chunk_children, root_cid


def _min_surface_pos(cid, chunks, chunk_children, pos_of, cache, visited=None):
    """
    Return the minimum surface position among all tokens in the subtree of cid.

    pos_of : dict  token_id → 0-based index in the CURRENT token sequence.
    The current sequence may be reference order or any variant order — this
    is how child ordering automatically adapts for variant trees.

    Uses memoisation (cache) and a visited set to break cycles.
    A cycle would mean a chunk is its own ancestor in the dependency tree,
    which should not occur in valid UD data but is guarded against anyway.
    """
    if cid in cache:
        return cache[cid]

    visited = (visited or set()) | {cid}

    # Collect positions of all tokens directly inside this chunk
    positions = [pos_of.get(t['id'], 999) for t in chunks[cid]['tokens']]

    # Recurse into children (skip any already in the visited path)
    for child_cid in chunk_children.get(cid, []):
        if child_cid not in visited:
            positions.append(
                _min_surface_pos(child_cid, chunks, chunk_children, pos_of, cache, visited)
            )

    result      = min(positions) if positions else 999
    cache[cid]  = result
    return result


def _build_chunk_node(cid, chunks, chunk_children, pos_of, min_pos_cache,
                      visited=None, depth=0):
    """
    Recursively build a constituency tree node for chunk `cid`.

    Node representation
    -------------------
    Two kinds of nodes (distinguished by the type of children[0]):

        Pre-terminal  — a POS tag directly over one word:
            (xpos_str, [word_str])
            e.g.  ('NN', ['मस्जिदों'])

        Internal node — a chunk or sentence label over child nodes:
            (label_str, [child_node, …])
            e.g.  ('NP', [('JJ', ['बड़ी']), ('NN', ['मस्जिदों']), ('PSP', ['में'])])

    Child assembly
    --------------
    Each internal node has two kinds of children:
        1. Own tokens — the tokens that BELONG to this chunk, each becoming
           a pre-terminal node (xpos, [word]).
        2. Child chunks — other chunks that attach to this chunk in the
           inter-chunk dependency tree, each becoming a recursive sub-node.

    Both kinds are placed into a single list and sorted by minimum surface
    position so the resulting tree preserves the sentence's word order.

    Cycle / depth guard
    -------------------
    If a cycle is detected (cid already in visited) or recursion depth
    exceeds 100, the chunk is flattened to its own pre-terminals only.
    This guards against malformed dependency annotations.
    """
    if visited is None:
        visited = set()

    if cid in visited or depth > 100:
        # Cycle guard: flatten this chunk to sorted pre-terminals
        chunk    = chunks[cid]
        elements = sorted(
            [(pos_of.get(t['id'], t['id']), (t['xpos'], [t['word']]))
             for t in chunk['tokens']],
            key=lambda x: x[0]
        )
        return (chunk['label'], [e[1] for e in elements])

    visited = visited | {cid}
    chunk   = chunks[cid]
    label   = chunk['label']

    # Collect (surface_position, node) pairs — sorted before final assembly
    elements = []

    # 1. Own tokens → pre-terminal nodes
    for tok in chunk['tokens']:
        # pos_of gives the 0-based index in the current (possibly reordered) list
        surf = pos_of.get(tok['id'], tok['id'])
        elements.append((surf, (tok['xpos'], [tok['word']])))

    # 2. Child chunks → recursive sub-nodes
    for child_cid in chunk_children.get(cid, []):
        child_node = _build_chunk_node(
            child_cid, chunks, chunk_children, pos_of, min_pos_cache, visited, depth + 1
        )
        # Sort key = leftmost surface position in the ENTIRE child subtree
        # (not just the child chunk's own tokens, because the child may have
        #  grandchildren that appear earlier in the sentence)
        min_pos = _min_surface_pos(
            child_cid, chunks, chunk_children, pos_of, min_pos_cache, visited
        )
        elements.append((min_pos, child_node))

    # Sort all elements by surface position to preserve word order
    elements.sort(key=lambda x: x[0])
    return (label, [e[1] for e in elements])


def tokens_to_constituency_tree(tokens):
    """
    Build a constituency tree from a list of token dicts.

    The ORDER of the list determines surface positions — list index 0 is
    the leftmost word.  This means the same function handles both:
        • Reference sentences (tokens in original CoNLL-U order)
        • Variant sentences   (tokens reordered by score_from_tokens_and_order)

    Input:
        tokens — list of token dicts (fields: id, word, xpos, head, deprel,
                 chunk_id, chunk_type).  Pass in the desired surface order.

    Output:
        ('S', [root_node])  or  None for an empty token list.

    Node representation:
        Pre-terminal : (xpos, [word])
        Internal     : (label, [node, …])

    Example for "इसे नवाब शाहजेहन ने बनवाया था ।" (canonical SOV):

        ('S', [                              ← sentence node
            ('VGF', [                        ← root = VGF chunk (verb head)
                ('NP',   [                   ← NP chunk (obj) depends on VGF
                    ('PRP',  ['इसे'])]),
                ('NP',   [                   ← NP2 chunk (subj) depends on VGF
                    ('NN',   ['नवाब']),
                    ('NNP',  ['शाहजेहन']),
                    ('PSP',  ['ने'])]),
                ('VM',   ['बनवाया']),         ← VGF's own tokens as pre-terminals
                ('VAUX', ['था']),
                ('SYM',  ['।']),             ← BLK chunk punct
            ])
        ])

    For the OSV variant "नवाब शाहजेहन ने इसे बनवाया था ।":
        Same attachment structure, but NP2 (subj) now appears before NP (obj)
        in VGF's children list because it is leftmost in the reordered sequence.
    """
    if not tokens:
        return None

    # pos_of maps token_id → 0-based index in the provided (possibly reordered) list.
    # This is the key to handling variants: the same token (same id) gets a different
    # surface position depending on whether it's in the reference or variant ordering.
    pos_of = {tok['id']: i for i, tok in enumerate(tokens)}

    chunks, chunk_order         = _group_chunks(tokens)
    chunk_children, root_cid    = _inter_chunk_tree(chunks, chunk_order)
    min_pos_cache               = {}   # memoisation for _min_surface_pos

    root_node = _build_chunk_node(root_cid, chunks, chunk_children, pos_of, min_pos_cache)
    return ('S', [root_node])


# ── 3. PTB BRACKET FORMAT ─────────────────────────────────────────────────────

def node_to_bracket(node):
    """
    Render a constituency tree node as a Penn Treebank bracket string.

    Pre-terminal  ('NN', ['मस्जिदों'])
        → '(NN मस्जिदों)'

    Internal      ('NP', [('JJ', ['बड़ी']), ('NN', ['मस्जिदों']), ('PSP', ['में'])])
        → '(NP (JJ बड़ी) (NN मस्जिदों) (PSP में))'

    The output is compatible with Modelblocks' .mrg input format.  Write one
    tree per line into a .mrg file and pass it to Modelblocks for incremental
    PCFG surprisal computation.
    """
    label, children = node
    if not children:
        return f'({label})'
    # Distinguish pre-terminal (children[0] is a word string) from internal node
    if isinstance(children[0], str):
        return f'({label} {children[0]})'
    # Recurse: each child is itself a node
    inner = ' '.join(node_to_bracket(c) for c in children)
    return f'({label} {inner})'


def tree_to_bracket(tree):
    """
    Convert a full ('S', [root_node]) tree to a PTB bracket string.
    Returns '' for None input (empty / unparseable sentence).
    """
    if tree is None:
        return ''
    return node_to_bracket(tree)


# ── 4. PCFG INDUCTION ─────────────────────────────────────────────────────────

def _collect_rules(node, phrasal_counts, lexical_counts, phrasal_totals, lexical_totals):
    """
    Walk a constituency tree node and accumulate rule counts.

    Two rule types:

        Phrasal rule  (internal node):
            lhs  = chunk label     e.g. 'NP'
            rhs  = tuple of child labels  e.g. ('JJ', 'NN', 'PSP')
            → models the syntactic structure of a phrase

        Lexical rule  (pre-terminal):
            lhs  = POS tag    e.g. 'NN'
            rhs  = word form  e.g. 'मस्जिदों'
            → models word generation from a POS tag

    Counts are accumulated in the provided dicts (mutated in-place).
    totals[lhs] tracks the denominator for normalisation.
    """
    label, children = node
    if not children:
        return  # empty node — nothing to count

    if isinstance(children[0], str):
        # Pre-terminal node: emit a lexical rule  xpos → word
        lexical_counts[label][children[0]] += 1
        lexical_totals[label]              += 1
        return

    # Internal node: emit a phrasal rule  label → (child_label_1, …, child_label_n)
    child_labels = tuple(c[0] for c in children)
    phrasal_counts[label][child_labels] += 1
    phrasal_totals[label]               += 1

    # Recurse into all children (both internal nodes and pre-terminals)
    for child in children:
        _collect_rules(child, phrasal_counts, lexical_counts, phrasal_totals, lexical_totals)


class DeepPCFG:
    """
    PCFG induced from full dependency-projected constituency trees.

    Two types of rules, each with add-1 (Laplace) smoothing:

        Phrasal  label → (child_label_1, …, child_label_n)
        Lexical  xpos  → word

    Smoothing formula (same as pcfg_features.PCFG):
        P(rhs | lhs) = (count(rhs) + 1) / (total(lhs) + num_distinct_rhs(lhs))

    The smoothed floor for an unseen rhs of a known lhs is:
        floor = 1 / (total(lhs) + num_distinct_rhs(lhs) + 1)

    Unknown lhs → -30.0 (near-zero log probability, prevents division by zero).

    Sentence log probability:
        log P(tree) = Σ phrasal_log_prob  +  Σ lexical_log_prob

    For variant scoring, lexical log probs CANCEL in the delta because the
    words are identical between reference and variant — only reordered.
    Therefore only phrasal rules drive any difference in delta_deep_pcfg.
    """

    def __init__(self):
        # Raw counts — updated by add_tree(), used by compute_log_probs()
        self._phrasal_counts = defaultdict(lambda: defaultdict(int))
        self._lexical_counts = defaultdict(lambda: defaultdict(int))
        self._phrasal_totals = defaultdict(int)  # total phrasal rules seen per lhs
        self._lexical_totals = defaultdict(int)  # total lexical rules seen per lhs

    def add_tree(self, tree):
        """Incorporate one constituency tree into the raw rule counts."""
        if tree is None:
            return
        _collect_rules(
            tree,
            self._phrasal_counts, self._lexical_counts,
            self._phrasal_totals, self._lexical_totals,
        )

    def compute_log_probs(self):
        """
        Convert raw counts to smoothed log probabilities.

        Must be called once after all add_tree() calls, before any scoring.
        Populates _phrasal_log_probs, _lexical_log_probs, and floor dicts.
        """
        # Phrasal rules: label → {rhs_tuple: log_prob}
        self._phrasal_log_probs = {}
        self._phrasal_floor     = {}
        for lhs, rhs_dict in self._phrasal_counts.items():
            total   = self._phrasal_totals[lhs]
            n_rules = len(rhs_dict)
            # Add-1 smoothed log probability for each seen rhs
            self._phrasal_log_probs[lhs] = {
                rhs: math.log((cnt + 1) / (total + n_rules))
                for rhs, cnt in rhs_dict.items()
            }
            # Floor: log prob for any UNSEEN rhs of a known lhs
            self._phrasal_floor[lhs] = math.log(1.0 / (total + n_rules + 1))

        # Lexical rules: xpos → {word: log_prob}
        self._lexical_log_probs = {}
        self._lexical_floor     = {}
        for lhs, rhs_dict in self._lexical_counts.items():
            total   = self._lexical_totals[lhs]
            n_rules = len(rhs_dict)
            self._lexical_log_probs[lhs] = {
                rhs: math.log((cnt + 1) / (total + n_rules))
                for rhs, cnt in rhs_dict.items()
            }
            self._lexical_floor[lhs] = math.log(1.0 / (total + n_rules + 1))

    def phrasal_log_prob(self, lhs, rhs_tuple):
        """
        Return log P(rhs_tuple | lhs) for a phrasal rule, with smoothing.

        lhs known, rhs seen   → smoothed log prob (negative float)
        lhs known, rhs unseen → _phrasal_floor[lhs]  (small negative)
        lhs unknown           → -30.0  (≈ e^{-30} ≈ 10^{-13})
        """
        if lhs not in self._phrasal_log_probs:
            return -30.0
        return self._phrasal_log_probs[lhs].get(
            rhs_tuple, self._phrasal_floor.get(lhs, -30.0)
        )

    def lexical_log_prob(self, xpos, word):
        """
        Return log P(word | xpos) for a lexical rule, with smoothing.

        xpos known, word seen   → smoothed log prob
        xpos known, word unseen → _lexical_floor[xpos]
        xpos unknown            → -30.0
        """
        if xpos not in self._lexical_log_probs:
            return -30.0
        return self._lexical_log_probs[xpos].get(
            word, self._lexical_floor.get(xpos, -30.0)
        )


def build_pcfg_from_trees(trees):
    """
    Induce a DeepPCFG from an iterable of constituency trees.

    Input:  iterable of ('S', [root_node]) trees; None entries are skipped.
    Output: trained DeepPCFG object with log_probs computed.

    Called twice in the main pipeline:
        1. Once per CV fold   (training on ~80% of HUTB trees)
        2. Once for full PCFG (all HUTB trees, used for non-HUTB sentences)
    """
    pcfg = DeepPCFG()
    for tree in trees:
        pcfg.add_tree(tree)         # None trees are silently skipped inside add_tree
    pcfg.compute_log_probs()
    return pcfg


# ── 5. SCORING ────────────────────────────────────────────────────────────────

def _score_node(node, pcfg):
    """
    Recursively compute log P(subtree) for one constituency tree node.

    Pre-terminal : returns lexical_log_prob(xpos, word)
    Internal     : returns phrasal_log_prob(label, child_labels)
                            + Σ _score_node(child, pcfg) for each child

    The total over the entire tree equals log P(tree) by the PCFG factorisation.
    Surprisal = -log P(tree) is then returned by score_tree().
    """
    label, children = node
    if not children:
        return 0.0  # empty node contributes nothing

    if isinstance(children[0], str):
        # Pre-terminal: score the lexical generation of a word from its POS tag
        return pcfg.lexical_log_prob(label, children[0])

    # Internal node: score the phrasal rule, then recurse into children
    child_labels = tuple(c[0] for c in children)
    log_p = pcfg.phrasal_log_prob(label, child_labels)
    for child in children:
        log_p += _score_node(child, pcfg)
    return log_p


def score_tree(tree, pcfg):
    """
    Compute PCFG surprisal for a constituency tree.

        surprisal = -log P(tree)
                  = -(sum of all phrasal and lexical rule log probs in the tree)

    Returns float('inf') for None trees (unparseable sentences).
    """
    if tree is None:
        return float('inf')
    return -_score_node(tree, pcfg)


def score_from_tokens(tokens, pcfg):
    """Build a reference-order constituency tree from tokens and score it."""
    return score_tree(tokens_to_constituency_tree(tokens), pcfg)


def score_from_tokens_and_order(tokens, order, pcfg):
    """
    Score a variant sentence given the original token list and variant order.

    Input:
        tokens — original token list (reference order) with chunk annotations.
                 Each token must have: id, chunk_id, chunk_type, head, xpos, word.
        order  — list of token IDs in the variant's surface order.
                 e.g. [3, 1, 2, 4] means token-3 appears first.
        pcfg   — trained DeepPCFG object.

    How this works:
        1. Build id → token dict from the original list
        2. Reorder tokens according to `order`
        3. Call tokens_to_constituency_tree(reordered)
           — list index is used as surface position, so the tree's child
             ordering automatically reflects the variant's word order
           — inter-chunk attachment (from HEAD pointers) stays unchanged
        4. Score the resulting variant tree

    Why chunk attachment is preserved:
        Variants permute whole dependency subtrees of the root verb.
        Each chunk's head token still has the same HEAD dependency, pointing
        to the same parent chunk.  Only the surface positions change.
    """
    tok_by_id = {t['id']: t for t in tokens}
    # Filter missing ids (safety: variant order should always be a permutation of token ids)
    reordered = [tok_by_id[tid] for tid in order if tid in tok_by_id]
    return score_tree(tokens_to_constituency_tree(reordered), pcfg)


# ── 6. CROSS-VALIDATION ───────────────────────────────────────────────────────

def compute_deep_pcfg_cv(all_records, study_sentences, n_folds=5, seed=42):
    """
    5-fold cross-validation to score reference sentences without data leakage.

    Mirrors compute_pcfg_surprisal_cv() in pcfg_features.py, but uses full
    constituency trees instead of the flat 2-level chunk grammar.

    Why CV is needed:
        Reference sentences come from HDTB — the same corpus we train the
        PCFG on.  If we score a sentence with a grammar that trained on it,
        the grammar has memorised the sentence and assigns it artificially
        high probability (artificially low surprisal).  CV holds each
        reference sentence out from the training fold that scores it.

    Bias-free variant scoring:
        Variants are scored with the SAME fold PCFG as their reference.
        If references used a weak fold PCFG but variants used the full PCFG,
        we would introduce a systematic downward bias on reference surprisal —
        making reference sentences appear harder to predict than they are,
        just because their model is weaker.  Same fold = same model strength.

    Input:
        all_records     — list of record dicts from extract_trees_from_conllu(),
                          each with 'sentence' and 'tree' keys.
        study_sentences — list/set of reference surface strings to score.
        n_folds         — number of CV folds (default 5, matching the paper).
        seed            — random seed for reproducible fold assignment.

    Output:
        sent_to_pcfg : dict  surface_str → (surprisal, fold_pcfg)
        full_pcfg    : DeepPCFG trained on all records
                       (used as fallback for sentences not in HUTB)
    """
    rng = random.Random(seed)

    # Index records by surface string for fast lookup
    surface_to_record = {r['sentence']: r for r in all_records}

    study_records = [surface_to_record[s] for s in study_sentences if s in surface_to_record]
    missing       = [s for s in study_sentences if s not in surface_to_record]

    print(f"  Study sentences matched : {len(study_records)}")
    print(f"  Study sentences missing : {len(missing)}")

    # Shuffle before splitting so folds are random (seed ensures reproducibility)
    rng.shuffle(study_records)

    # Split into n_folds folds; last fold absorbs any remainder
    fold_size = max(1, len(study_records) // n_folds)
    folds = [
        study_records[
            k * fold_size : (k + 1) * fold_size if k < n_folds - 1 else len(study_records)
        ]
        for k in range(n_folds)
    ]

    # Full PCFG: trained on ALL HUTB trees — used for sentences not in HUTB
    print("  Training full DeepPCFG on all HUTB trees ...")
    full_pcfg = build_pcfg_from_trees(r['tree'] for r in all_records)

    sent_to_pcfg = {}

    # Score sentences not found in HUTB with the full PCFG (no leakage risk)
    for sent in missing:
        # Construct pseudo-tokens with no chunk structure (flat tree)
        pseudo_tokens = [
            {'id': i + 1, 'word': w, 'xpos': 'X', 'head': 0, 'deprel': 'root',
             'chunk_id': None, 'chunk_type': 'head'}
            for i, w in enumerate(sent.split())
        ]
        tree = tokens_to_constituency_tree(pseudo_tokens)
        sent_to_pcfg[sent] = (score_tree(tree, full_pcfg), full_pcfg)

    # CV folds: each reference is scored by a PCFG that never trained on it
    print(f"  Running {n_folds}-fold CV on {len(study_records)} study records ...")
    for k, test_fold in enumerate(folds):
        test_surfaces = {r['sentence'] for r in test_fold}

        # Hold out ALL HUTB trees matching the test fold sentences
        # (not just the study subset — hold-out is over HUTB membership)
        train_trees = (r['tree'] for r in all_records if r['sentence'] not in test_surfaces)
        fold_pcfg   = build_pcfg_from_trees(train_trees)

        print(f"    Fold {k + 1}/{n_folds}: "
              f"train_size={len(all_records) - len(test_fold)}, "
              f"test_size={len(test_fold)}")

        for rec in test_fold:
            surp = score_tree(rec['tree'], fold_pcfg)
            # Store BOTH the surprisal AND the fold PCFG.
            # The fold PCFG is needed later so variants of this reference
            # can be scored under the same model strength.
            sent_to_pcfg[rec['sentence']] = (surp, fold_pcfg)

    return sent_to_pcfg, full_pcfg


# ── 7. CoNLL-U TREE EXTRACTION ────────────────────────────────────────────────

def extract_trees_from_conllu(filepath):
    """
    Read a CoNLL-U file and return a list of record dicts, one per sentence.

    Each record:
        'sentence' : str           — surface string (space-joined words)
        'tokens'   : [token_dict]  — full token list in reference order
        'tree'     : ('S', [node]) — dependency-projected constituency tree

    This is the main data source for compute_deep_pcfg_features().

    To write PTB-format .mrg files for Modelblocks:

        records = extract_trees_from_conllu('hi_hdtb-ud-train.conllu')
        with open('hdtb_train.mrg', 'w', encoding='utf-8') as f:
            for rec in records:
                f.write(tree_to_bracket(rec['tree']) + '\\n')
    """
    records   = []
    sentences = parse_conllu_sentences(filepath)
    for tokens in sentences:
        surface = ' '.join(t['word'] for t in tokens)
        tree    = tokens_to_constituency_tree(tokens)
        records.append({'sentence': surface, 'tokens': tokens, 'tree': tree})
    return records


# ── 8. PUBLIC API ─────────────────────────────────────────────────────────────

def compute_deep_pcfg_features(dataset, all_records, n_folds=5):
    """
    Compute deep-PCFG surprisal delta for all (reference, variant) pairs.

    Analogous to compute_pcfg_features() in pcfg_features.py, but uses full
    dependency-projected constituency trees (multi-level phrasal rules) rather
    than the flat 2-level chunk grammar.

    Key difference from the flat grammar:
        Flat grammar delta:  driven entirely by the S-rule (chunk sequence order)
        Deep grammar delta:  driven by ALL phrasal rules at every level of the tree
                            (e.g. which NP modifier precedes the head noun also counts)

    Input:
        dataset     — list of pair dicts, each containing:
                          'reference' : str          — reference surface string
                          'variant'   : str          — variant surface string
                          'tokens'    : [token_dict] — original tokens with chunk_id/chunk_type
                          'order'     : [token_id]   — token IDs in variant surface order
        all_records — output of extract_trees_from_conllu() for the HUTB train file
        n_folds     — number of CV folds (default 5, matching the paper)

    Output:
        list of pair dicts with three new keys added to each item:
            'deep_pcfg_reference' : float — PCFG surprisal of the reference tree
            'deep_pcfg_variant'   : float — PCFG surprisal of the variant tree
            'delta_deep_pcfg'     : float — reference − variant
                                    Negative = reference preferred by grammar
                                    Positive = variant preferred

    Delta convention: reference − variant, matching all other delta columns.
    """
    study_sentences = list({d['reference'] for d in dataset})
    print(f"[DeepPCFG] {len(study_sentences)} unique reference sentences")
    print(f"[DeepPCFG] {len(dataset)} total pairs")

    # Step 1: 5-fold CV to score all reference sentences without leakage
    ref_surprisal, full_pcfg = compute_deep_pcfg_cv(all_records, study_sentences, n_folds)

    # Step 2: Score variants using the SAME fold PCFG as their reference
    print("[DeepPCFG] Scoring variants ...")
    results = []
    for i, item in enumerate(dataset):
        if i % 10_000 == 0:
            print(f"  {i}/{len(dataset)}")

        # Look up reference surprisal and the fold PCFG for this sentence
        ref_entry        = ref_surprisal.get(item['reference'], (float('nan'), full_pcfg))
        ref_s, fold_pcfg = ref_entry

        tokens = item.get('tokens', [])
        order  = item.get('order',  [])

        # Reconstruct the variant tree by reordering tokens, then score
        var_s = score_from_tokens_and_order(tokens, order, fold_pcfg)

        results.append({
            **item,
            'deep_pcfg_reference': ref_s,
            'deep_pcfg_variant':   var_s,
            'delta_deep_pcfg':     ref_s - var_s,
        })

    return results


# ── 9. SANITY CHECK ───────────────────────────────────────────────────────────

if __name__ == '__main__':
    import time

    TRAIN_PATH = 'data/raw/UD_Hindi-HDTB/hi_hdtb-ud-train.conllu'

    print('=== Deep PCFG / Constituency Trees Sanity Check ===\n')

    # ── Extract trees ────────────────────────────────────────────────────────
    print(f'Extracting trees from {TRAIN_PATH} ...')
    t0      = time.time()
    records = extract_trees_from_conllu(TRAIN_PATH)
    print(f'  {len(records)} trees extracted in {time.time() - t0:.1f}s\n')

    # ── Show sample trees ────────────────────────────────────────────────────
    print('Sample constituency trees (PTB bracket format):')
    for rec in records[:4]:
        bracket = tree_to_bracket(rec['tree'])
        print(f'  Sentence : {rec["sentence"][:65]}')
        print(f'  Tree     : {bracket[:140]}')
        print()

    # ── Train PCFG ───────────────────────────────────────────────────────────
    print('Training full DeepPCFG on all trees ...')
    t0   = time.time()
    pcfg = build_pcfg_from_trees(r['tree'] for r in records)
    n_phrasal = sum(len(v) for v in pcfg._phrasal_log_probs.values())
    n_lexical = sum(len(v) for v in pcfg._lexical_log_probs.values())
    print(f'  Phrasal rules : {n_phrasal:,}')
    print(f'  Lexical rules : {n_lexical:,}')
    print(f'  Training time : {time.time() - t0:.1f}s\n')

    # The flat 2-level grammar in pcfg_features.py has ~57k rules.
    # The deep grammar should have more phrasal rules from recursive structure
    # and more lexical rules (one per distinct xpos/word pair in the corpus).

    # ── Most common phrasal rules ─────────────────────────────────────────────
    print('Most common phrasal rules (top 10):')
    all_phrasal = [
        (lhs, rhs, cnt)
        for lhs, rhs_dict in pcfg._phrasal_counts.items()
        for rhs, cnt in rhs_dict.items()
    ]
    all_phrasal.sort(key=lambda x: x[2], reverse=True)
    for lhs, rhs, cnt in all_phrasal[:10]:
        print(f'  {lhs:8s} → {" ".join(rhs):<55s}  count={cnt}')
    print()

    # ── Sample surprisal values ───────────────────────────────────────────────
    print('Sample surprisal values (full PCFG, in-sample):')
    for rec in records[:5]:
        s = score_tree(rec['tree'], pcfg)
        print(f'  surprisal={s:8.2f}  |  {rec["sentence"][:55]}')
    print()

    # ── Benchmark scoring ─────────────────────────────────────────────────────
    print('Benchmarking: score 500 trees ...')
    t0 = time.time()
    for rec in records[:500]:
        score_tree(rec['tree'], pcfg)
    elapsed = time.time() - t0
    print(f'  {elapsed * 1000:.0f} ms total  ({elapsed / 500 * 1000:.2f} ms/sentence)')
    print(f'  Estimate for 92,000 pairs: {92_000 * elapsed / 500 / 60:.1f} minutes\n')

    # ── 5-fold CV on first 100 sentences ─────────────────────────────────────
    print('Running 5-fold CV on first 100 study sentences ...')
    study = [r['sentence'] for r in records[:100]]
    t0    = time.time()
    ref_s, _ = compute_deep_pcfg_cv(records, study, n_folds=5)
    print(f'  CV completed in {time.time() - t0:.1f}s')
    print('\nSample CV surprisal values (held-out, unbiased):')
    for sent in study[:5]:
        surp, _ = ref_s[sent]
        print(f'  CV surprisal={surp:8.2f}  |  {sent[:50]}')

    # ── Write sample .mrg file ────────────────────────────────────────────────
    # This is the format Modelblocks expects as input.
    # One bracketed tree per line.
    MRG_OUT = 'data/processed/sample_hdtb.mrg'
    print(f'\nWriting first 20 trees to {MRG_OUT} (Modelblocks .mrg format) ...')
    import os
    os.makedirs('data/processed', exist_ok=True)
    with open(MRG_OUT, 'w', encoding='utf-8') as f:
        for rec in records[:20]:
            f.write(tree_to_bracket(rec['tree']) + '\n')
    print('  Done.')

    print('\n=== Complete ===')
