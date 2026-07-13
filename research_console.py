"""
================================================================================
GENESIS RESEARCH CONSOLE
A mechanistic-interpretability research platform built on top of
genesis_micro_lm.py.
================================================================================

WHAT THIS FILE DOES NOT DO
--------------------------------------------------------------------------------
This file does not modify genesis_micro_lm.py in any way. It does not
redefine the tokenizer, the training loop, the optimizer, the attention
mechanism, the feed-forward network, the gradient formulas, or save/load.
Every one of those is imported and used exactly as it exists in that file.
Where this console needs the model's internal math (e.g. to run a
counterfactual "what if this one attention weight were different" test),
it reuses the *exact same* validated primitive functions the model itself
uses (layer_norm_forward/backward, mat_vec, mat_T_vec, outer, relu,
softmax, cross_entropy_and_grad) -- it never re-derives new formulas.

WHAT THIS FILE DOES
--------------------------------------------------------------------------------
It wraps a trained GenesisMicroLM in a ResearchConsole that can:
  - inspect every weight, bias, embedding and neuron
  - trace a full forward pass stage by stage
  - measure attention patterns (entropy, averages, extremes)
  - attribute a prediction to the neurons / attention connections /
    embedding dimensions / weights that most influenced it, using
    exact gradients (gradient x activation "saliency") computed from
    a dedicated single-position backward pass built out of the model's
    own primitive functions, cross-checked against finite differences
  - measure weight importance by direct perturbation (change a weight,
    re-run inference, measure the output change, restore)
  - run knowledge-localization experiments (ablate one neuron / one
    embedding dimension / one whole layer / one attention connection,
    and observe what breaks)
  - trace the strongest single computational path through the network
    for a given prediction ("circuit discovery" -- honestly scoped to
    the model's actual one-hidden-layer architecture)
  - edit a stored fact directly in the weights, without retraining, and
    report every other prediction that changed as a side effect
  - run layer- and embedding-level algebra experiments (zero / noise /
    scale / duplicate a layer; swap / average / ablate / rotate parts
    of the embedding space)
  - report which training examples are memorized vs. testably
    generalized, using an honest leave-one-out retrain (calling the
    model's own, unmodified train() method on a held-out split)
  - render everything as plain ASCII -- no plotting libraries

METHODOLOGY NOTES (read this before trusting a number)
--------------------------------------------------------------------------------
  * "Contribution" / "influence" scores use gradient x activation
    saliency: for a chosen output (usually the model's own top
    prediction), we backpropagate a single-position loss and multiply
    each activation's gradient by its own value. This is a first-order
    (linear) approximation of "if this activation were slightly
    smaller, the predicted logit would change by roughly this much."
    It is a standard, well-understood approximation -- not a claim of
    exact causal effect. Where an exact effect is needed (e.g. weight
    importance, knowledge localization), we instead directly perturb
    the model and re-run inference, which measures the true effect at
    the cost of being local to the one perturbation tested.
  * "Circuit discovery" is scoped honestly: this model has exactly one
    hidden feed-forward layer, so there is no multi-hop neuron-to-
    neuron chain to discover inside it. What we trace instead is the
    real computational path that exists: embedding dimension -> hidden
    neuron -> output dimension -> logit.
  * Where a question cannot be answered from measurable quantities
    (e.g. "is this fact localized or distributed" when the ablation
    results are ambiguous), the report says so rather than guessing.
================================================================================
"""

import math
import random
import copy

from genesis_micro_lm import (
    Tokenizer,
    GenesisMicroLM,
    DATASET,
    D_MODEL,
    D_FF,
    MAX_SEQ_LEN,
    dot,
    vec_add,
    vec_sub,
    vec_scale,
    mat_vec,
    mat_T_vec,
    outer,
    softmax,
    relu,
    relu_grad_mask,
    layer_norm_forward,
    layer_norm_backward,
    cross_entropy_and_grad,
    zeros_vector,
    random_vector,
)


# ==============================================================================
# SECTION 1 : ASCII VISUALIZATION PRIMITIVES
# ==============================================================================
# One shared set of ASCII rendering helpers, reused by every "visualization"
# feature below (histograms, heatmaps, bar charts) instead of one-off
# formatting code scattered through the file.
# ==============================================================================

_DENSITY_CHARS = " .:-=+*#%@"


def ascii_bar(value, max_value, width=30, fill="#"):
    """A single horizontal bar of length proportional to value/max_value."""
    if max_value <= 0:
        filled = 0
    else:
        filled = int(round(width * min(abs(value), max_value) / max_value))
    filled = max(0, min(width, filled))
    return fill * filled + " " * (width - filled)


def ascii_density_char(value, max_value):
    """Maps a value in [0, max_value] to one character of increasing 'ink'."""
    if max_value <= 0:
        idx = 0
    else:
        frac = max(0.0, min(1.0, abs(value) / max_value))
        idx = int(round(frac * (len(_DENSITY_CHARS) - 1)))
    return _DENSITY_CHARS[idx]


def ascii_histogram(values, bins=10, width=30):
    """Prints a text histogram of `values` split into `bins` equal-width buckets."""
    if not values:
        print("  (no values)")
        return
    lo, hi = min(values), max(values)
    if lo == hi:
        hi = lo + 1e-9
    bucket_width = (hi - lo) / bins
    counts = [0] * bins
    for v in values:
        idx = int((v - lo) / bucket_width)
        if idx >= bins:
            idx = bins - 1
        counts[idx] += 1
    max_count = max(counts) if counts else 1
    for b in range(bins):
        lo_b = lo + b * bucket_width
        hi_b = lo_b + bucket_width
        bar = ascii_bar(counts[b], max_count, width=width)
        print(f"  [{lo_b:7.4f}, {hi_b:7.4f}) | {bar} {counts[b]}")


# ==============================================================================
# SECTION 2 : MATH / ANALYSIS HELPERS
# ==============================================================================

def cosine_similarity(a, b):
    """cos(theta) between two equal-length vectors. 1.0 = identical direction."""
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot(a, b) / (na * nb)


def euclidean_distance(a, b):
    """Straight-line distance between two equal-length vectors."""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def vector_norm(a):
    """L2 (Euclidean) norm of a vector."""
    return math.sqrt(sum(x * x for x in a))


def mean(values):
    return sum(values) / len(values) if values else 0.0


def variance(values):
    if not values:
        return 0.0
    m = mean(values)
    return sum((v - m) ** 2 for v in values) / len(values)


def median(values):
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 0:
        return (s[mid - 1] + s[mid]) / 2.0
    return s[mid]


def percentile(values, p):
    """p in [0, 100]. Simple nearest-rank percentile, no interpolation library needed."""
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1)))))
    return s[k]


def entropy_bits(probs):
    """Shannon entropy, in bits, of a probability distribution (list summing to ~1)."""
    total = 0.0
    for p in probs:
        if p > 1e-12:
            total -= p * math.log2(p)
    return total


# ==============================================================================
# SECTION 3 : THE RESEARCH CONSOLE
# ==============================================================================

class ResearchConsole:
    """
    Wraps a trained GenesisMicroLM instance and adds every inspection /
    experimentation capability described in the module docstring. Holds
    its own backup dictionaries so that any experiment can be undone --
    these backups are console-level bookkeeping only, not part of the
    model's own state.
    """

    def __init__(self, model, corpus_lines=None):
        self.model = model
        self.tokenizer = model.tokenizer
        self.corpus = corpus_lines if corpus_lines is not None else list(DATASET)

        # ---- Backups for reversible experiments (console-level only) ----
        self._weight_backups = {}      # (layer, row, col) -> original value   [single-weight edits]
        self._neuron_backups = {}      # (layer, neuron)   -> original row     [zero/randomize neuron]
        self._layer_backups = {}       # layer_name        -> original matrix  [zero/noise/scale/duplicate layer]
        self._embedding_backups = {}   # token             -> original vector  [embedding edits]
        self._output_layer_backup = None  # (Wout, bout) snapshot for knowledge editing

    # ------------------------------------------------------------------
    # Bootstrap: build a fresh, trained model using ONLY the model's own
    # unmodified Tokenizer / GenesisMicroLM / train().
    # ------------------------------------------------------------------
    @staticmethod
    def bootstrap(epochs=400, lr=0.15, print_every=100, corpus_lines=None):
        corpus_lines = corpus_lines if corpus_lines is not None else list(DATASET)
        tokenizer = Tokenizer()
        tokenizer.build_vocabulary(corpus_lines)
        model = GenesisMicroLM(tokenizer)
        model.train(corpus_lines, epochs=epochs, lr=lr, print_every=print_every)
        return ResearchConsole(model, corpus_lines)

    # ------------------------------------------------------------------
    # Small shared utilities
    # ------------------------------------------------------------------

    def _encode(self, sentence):
        return self.tokenizer.encode(sentence.strip().split())

    def _forward(self, sentence):
        words = sentence.strip().split()
        ids = self.tokenizer.encode(words)
        cache = self.model.forward(ids)
        return words, ids, cache

    def _predicted_id_at(self, cache, position):
        probs = cache["probs"][position]
        return max(range(len(probs)), key=lambda k: probs[k])

    def _weight_registry(self):
        return self.model._weight_registry()

    def _bias_registry(self):
        return self.model._bias_registry()

    def _all_weight_entries(self):
        """Yields (layer_name, row, col, value) for every trainable weight."""
        for name, W in self._weight_registry().items():
            for i, row in enumerate(W):
                for j, v in enumerate(row):
                    yield name, i, j, v

    # ==================================================================
    # WEIGHT INSPECTOR
    # ==================================================================

    def show_all_weights(self, layer=None):
        """
        Prints every weight: value, layer, neuron (row), index (col), and
        magnitude. Pass `layer` to restrict to one weight matrix -- for
        the full model this is several hundred lines by design (nothing
        hidden).
        """
        registry = self._weight_registry()
        names = [layer] if layer else list(registry.keys())
        for name in names:
            if name not in registry:
                print(f"Unknown layer '{name}'. Known layers: {list(registry.keys())}")
                continue
            W = registry[name]
            print(f"\n--- {name}  (shape {len(W)} x {len(W[0])}) ---")
            for i, row in enumerate(W):
                for j, v in enumerate(row):
                    print(f"  layer={name:5s} neuron={i:3d} index={j:3d} "
                          f"value={v:9.5f} magnitude={abs(v):8.5f}")

    def show_weight_statistics(self):
        """Overall statistics across every trainable weight in the model."""
        flat = [v for _, _, _, v in self._all_weight_entries()]
        print("\nOverall weight statistics (all layers combined):")
        print(f"  count   : {len(flat)}")
        print(f"  mean    : {mean(flat):.5f}")
        print(f"  std     : {math.sqrt(variance(flat)):.5f}")
        print(f"  median  : {median(flat):.5f}")
        print(f"  min     : {min(flat):.5f}")
        print(f"  max     : {max(flat):.5f}")
        near_zero = sum(1 for v in flat if abs(v) < 1e-3)
        print(f"  |w|<1e-3: {near_zero} ({100.0 * near_zero / len(flat):.1f}%)")

    def largest_weights(self, top_k=10):
        """Top-k weights by absolute magnitude, across every layer."""
        entries = sorted(self._all_weight_entries(), key=lambda e: abs(e[3]), reverse=True)[:top_k]
        print(f"\nTop {top_k} largest-magnitude weights:")
        for name, i, j, v in entries:
            print(f"  {name:5s}[{i:3d}][{j:3d}] = {v:9.5f}  (|w|={abs(v):.5f})")
        return entries

    def smallest_weights(self, top_k=10):
        """Bottom-k weights by absolute magnitude, across every layer."""
        entries = sorted(self._all_weight_entries(), key=lambda e: abs(e[3]))[:top_k]
        print(f"\nTop {top_k} smallest-magnitude weights:")
        for name, i, j, v in entries:
            print(f"  {name:5s}[{i:3d}][{j:3d}] = {v:9.5f}  (|w|={abs(v):.5f})")
        return entries

    def weight_histogram(self, layer=None, bins=10):
        """ASCII histogram of weight values, for one layer or the whole model."""
        if layer:
            registry = self._weight_registry()
            if layer not in registry:
                print(f"Unknown layer '{layer}'.")
                return
            flat = [v for row in registry[layer] for v in row]
            print(f"\nWeight histogram for '{layer}':")
        else:
            flat = [v for _, _, _, v in self._all_weight_entries()]
            print("\nWeight histogram (all layers):")
        ascii_histogram(flat, bins=bins)

    def weight_distribution(self, layer=None):
        """Percentile summary of the weight distribution (quartiles, tails)."""
        if layer:
            registry = self._weight_registry()
            if layer not in registry:
                print(f"Unknown layer '{layer}'.")
                return
            flat = [v for row in registry[layer] for v in row]
            label = layer
        else:
            flat = [v for _, _, _, v in self._all_weight_entries()]
            label = "all layers"
        print(f"\nWeight distribution ({label}):")
        for p in (0, 5, 25, 50, 75, 95, 100):
            print(f"  p{p:3d}: {percentile(flat, p):9.5f}")
        skew_indicator = mean(flat) - median(flat)
        print(f"  mean - median = {skew_indicator:+.5f} "
              f"({'right-skewed' if skew_indicator > 0 else 'left-skewed' if skew_indicator < 0 else 'symmetric'} tendency)")

    def layer_weight_statistics(self, layer):
        """Mean / std / min / max / count for one named weight matrix."""
        registry = self._weight_registry()
        if layer not in registry:
            print(f"Unknown layer '{layer}'. Known layers: {list(registry.keys())}")
            return
        flat = [v for row in registry[layer] for v in row]
        print(f"\nStatistics for layer '{layer}':")
        print(f"  shape : {len(registry[layer])} x {len(registry[layer][0])}")
        print(f"  mean  : {mean(flat):.5f}   std : {math.sqrt(variance(flat)):.5f}")
        print(f"  min   : {min(flat):.5f}   max : {max(flat):.5f}")

    def neuron_weight_statistics(self, layer, neuron):
        """Mean / std / min / max / L2 norm of one neuron's incoming weight row."""
        registry = self._weight_registry()
        if layer not in registry:
            print(f"Unknown layer '{layer}'.")
            return
        W = registry[layer]
        if not (0 <= neuron < len(W)):
            print(f"Neuron {neuron} out of range for '{layer}' (0..{len(W) - 1}).")
            return
        row = W[neuron]
        print(f"\nStatistics for {layer}[{neuron}]:")
        print(f"  mean : {mean(row):.5f}   std : {math.sqrt(variance(row)):.5f}")
        print(f"  min  : {min(row):.5f}   max : {max(row):.5f}")
        print(f"  L2 norm: {vector_norm(row):.5f}")

    def search_weight(self, value, tolerance=0.01):
        """Finds every weight within `tolerance` of `value`, across all layers."""
        matches = [(n, i, j, v) for n, i, j, v in self._all_weight_entries()
                   if abs(v - value) <= tolerance]
        print(f"\n{len(matches)} weight(s) within {tolerance} of {value}:")
        for name, i, j, v in matches[:50]:
            print(f"  {name:5s}[{i:3d}][{j:3d}] = {v:9.5f}")
        if len(matches) > 50:
            print(f"  ... and {len(matches) - 50} more")
        return matches

    def show_connection(self, layer, source, target):
        """
        Prints the weight connecting input unit `source` to output unit
        `target` within `layer` (i.e. W[target][source], since every
        weight matrix here is stored as out_dim x in_dim).
        """
        registry = self._weight_registry()
        if layer not in registry:
            print(f"Unknown layer '{layer}'.")
            return
        W = registry[layer]
        if not (0 <= target < len(W)) or not (0 <= source < len(W[0])):
            print(f"source/target out of range for '{layer}' "
                  f"(source: 0..{len(W[0]) - 1}, target: 0..{len(W) - 1}).")
            return
        v = W[target][source]
        print(f"Connection {layer}: input[{source}] -> output[{target}] = {v:.5f}")
        return v

    # ==================================================================
    # EMBEDDING INSPECTOR
    # ==================================================================

    def show_all_embeddings(self):
        """Prints the full token embedding table plus its norm per token."""
        print("\n--- Token embeddings (with L2 norm) ---")
        for tid in range(self.tokenizer.vocab_size):
            token = self.tokenizer.id_to_token[tid]
            vec = self.model.token_embedding[tid]
            print(f"  [{tid:3d}] {token:>12s} (|v|={vector_norm(vec):.4f}): "
                  + " ".join(f"{v:7.4f}" for v in vec))

    def show_embedding(self, token):
        """Prints one token's embedding vector and its norm."""
        if token not in self.tokenizer.token_to_id:
            print(f"'{token}' is not in the vocabulary.")
            return
        tid = self.tokenizer.token_to_id[token]
        vec = self.model.token_embedding[tid]
        print(f"embedding['{token}'] (id={tid}, |v|={vector_norm(vec):.4f}):")
        print("  " + " ".join(f"{v:7.4f}" for v in vec))
        return vec

    def embedding_norm(self, token):
        """L2 norm of a token's embedding vector."""
        if token not in self.tokenizer.token_to_id:
            print(f"'{token}' is not in the vocabulary.")
            return None
        tid = self.tokenizer.token_to_id[token]
        n = vector_norm(self.model.token_embedding[tid])
        print(f"|embedding['{token}']| = {n:.5f}")
        return n

    def embedding_similarity(self, token1, token2):
        """Cosine similarity AND Euclidean distance between two tokens' embeddings."""
        if token1 not in self.tokenizer.token_to_id or token2 not in self.tokenizer.token_to_id:
            print("One or both tokens are not in the vocabulary.")
            return None
        v1 = self.model.token_embedding[self.tokenizer.token_to_id[token1]]
        v2 = self.model.token_embedding[self.tokenizer.token_to_id[token2]]
        cos = cosine_similarity(v1, v2)
        dist = euclidean_distance(v1, v2)
        print(f"'{token1}' vs '{token2}':  cosine similarity = {cos:.5f}   "
              f"euclidean distance = {dist:.5f}")
        return cos, dist

    def nearest_embeddings(self, token, top_k=5):
        """
        Ranks every other token by cosine similarity to `token`'s embedding
        (nearest first), also showing Euclidean distance for each.
        """
        if token not in self.tokenizer.token_to_id:
            print(f"'{token}' is not in the vocabulary.")
            return []
        tid = self.tokenizer.token_to_id[token]
        v = self.model.token_embedding[tid]
        scored = []
        for other_id in range(self.tokenizer.vocab_size):
            if other_id == tid:
                continue
            ov = self.model.token_embedding[other_id]
            scored.append((self.tokenizer.id_to_token[other_id],
                            cosine_similarity(v, ov), euclidean_distance(v, ov)))
        scored.sort(key=lambda x: x[1], reverse=True)
        print(f"\nNearest neighbours of '{token}' by cosine similarity:")
        for name, cos, dist in scored[:top_k]:
            print(f"  {name:>12s}: cosine={cos:7.4f}  euclidean={dist:7.4f}")
        return scored[:top_k]

    def embedding_statistics(self):
        """Mean / std / min / max for the token and positional embedding tables."""
        for name, table in (("token_embedding", self.model.token_embedding),
                             ("positional_embedding", self.model.positional_embedding)):
            flat = [v for vec in table for v in vec]
            print(f"\n{name}: mean={mean(flat):.4f} std={math.sqrt(variance(flat)):.4f} "
                  f"min={min(flat):.4f} max={max(flat):.4f}")
        norms = [vector_norm(v) for v in self.model.token_embedding]
        print(f"\nToken embedding norms: mean={mean(norms):.4f} std={math.sqrt(variance(norms)):.4f} "
              f"min={min(norms):.4f} max={max(norms):.4f}")

    def _backup_embedding(self, token):
        if token not in self._embedding_backups:
            tid = self.tokenizer.token_to_id[token]
            self._embedding_backups[token] = list(self.model.token_embedding[tid])

    def edit_embedding(self, token, dimension, value):
        """Sets one dimension of a token's embedding, keeping a restorable backup."""
        if token not in self.tokenizer.token_to_id:
            print(f"'{token}' is not in the vocabulary.")
            return
        self._backup_embedding(token)
        tid = self.tokenizer.token_to_id[token]
        old = self.model.token_embedding[tid][dimension]
        self.model.token_embedding[tid][dimension] = value
        print(f"embedding['{token}'][{dimension}]: {old:.4f} -> {value:.4f}")

    def restore_embedding(self, token):
        """Restores a token's embedding to its value as of the last trained checkpoint seen."""
        if token not in self._embedding_backups:
            print(f"No backup recorded for '{token}'.")
            return
        tid = self.tokenizer.token_to_id[token]
        self.model.token_embedding[tid] = list(self._embedding_backups.pop(token))
        print(f"embedding['{token}'] restored.")

    # ==================================================================
    # NEURON INSPECTOR
    # ==================================================================
    # "Neuron" here means a row of a weight matrix -- most usefully the
    # feed-forward hidden layer ('ffn', 0..D_FF-1), but the same
    # machinery works for any layer's output units (e.g. 'Wout', 'Wq').
    # ==================================================================

    def show_neuron(self, layer, neuron):
        """Prints a neuron's incoming weights, bias, and current enabled/disabled status."""
        self.model.print_neuron_weights(layer, neuron)
        if layer == "ffn" or layer == "W1":
            disabled = neuron in self.model.disabled_neurons.get("ffn", set())
            print(f"  status: {'DISABLED (forced to 0)' if disabled else 'enabled'}")

    def disable_neuron(self, layer, neuron):
        """Forces this neuron's activation to zero on every forward pass (reversible, non-destructive)."""
        self.model.disable_neuron(layer, neuron)

    def enable_neuron(self, layer, neuron):
        """Re-enables a neuron disabled with disable_neuron()."""
        self.model.enable_neuron(layer, neuron)

    def zero_neuron(self, layer, neuron):
        """
        Destructively zeroes a neuron's incoming WEIGHTS (not just its
        activation) -- unlike disable_neuron, this permanently removes
        what the neuron learned until restore_neuron() is called.
        """
        registry = self._weight_registry()
        if layer not in registry:
            print(f"Unknown layer '{layer}'.")
            return
        key = (layer, neuron)
        if key not in self._neuron_backups:
            self._neuron_backups[key] = list(registry[layer][neuron])
        for j in range(len(registry[layer][neuron])):
            registry[layer][neuron][j] = 0.0
        print(f"{layer}[{neuron}] weights zeroed (backup saved).")

    def randomize_neuron(self, layer, neuron):
        """Replaces a neuron's incoming weight row with fresh random values."""
        registry = self._weight_registry()
        if layer not in registry:
            print(f"Unknown layer '{layer}'.")
            return
        key = (layer, neuron)
        if key not in self._neuron_backups:
            self._neuron_backups[key] = list(registry[layer][neuron])
        n_in = len(registry[layer][neuron])
        registry[layer][neuron] = random_vector(n_in)
        print(f"{layer}[{neuron}] weights randomized (backup saved).")

    def restore_neuron(self, layer, neuron):
        """Restores a neuron's weight row after zero_neuron() or randomize_neuron()."""
        key = (layer, neuron)
        if key not in self._neuron_backups:
            print(f"No backup recorded for {layer}[{neuron}].")
            return
        registry = self._weight_registry()
        registry[layer][neuron] = list(self._neuron_backups.pop(key))
        print(f"{layer}[{neuron}] restored.")

    def neuron_activation(self, sentence):
        """Prints the feed-forward hidden-layer activation vector for every position."""
        words, ids, cache = self._forward(sentence)
        print(f"\nFeed-forward hidden activations for '{sentence}':")
        for i, w in enumerate(words):
            h = cache["h"][i]
            print(f"  pos {i} ({w:>10s}): " + " ".join(f"{v:6.3f}" for v in h))
        return [cache["h"][i] for i in range(len(words))]

    def average_activation(self, neuron):
        """
        Mean / std / max activation of one feed-forward hidden neuron,
        measured across every position of every training example.
        """
        values = []
        for line in self.corpus:
            words = line.strip().split() + [self.tokenizer.EOS_TOKEN]
            ids = self.tokenizer.encode(words)
            cache = self.model.forward(ids)
            for h in cache["h"]:
                values.append(h[neuron])
        print(f"\nNeuron ffn[{neuron}] activation over the training corpus "
              f"({len(values)} position samples):")
        print(f"  mean={mean(values):.4f}  std={math.sqrt(variance(values)):.4f}  "
              f"max={max(values):.4f}  min={min(values):.4f}")
        sparsity = sum(1 for v in values if v == 0.0) / len(values)
        print(f"  fraction exactly zero (ReLU sparsity): {sparsity * 100:.1f}%")
        return values

    def most_active_neurons(self, sentence, top_k=5):
        """
        Ranks feed-forward hidden neurons by activation magnitude at the
        LAST position of `sentence` (the position that determines the
        next-token prediction).
        """
        words, ids, cache = self._forward(sentence)
        h = cache["h"][-1]
        ranked = sorted(range(len(h)), key=lambda k: abs(h[k]), reverse=True)[:top_k]
        print(f"\nMost active ffn neurons for '{sentence}' (last position):")
        for k in ranked:
            print(f"  neuron {k:3d}: activation={h[k]:.4f}")
        return ranked

    def least_active_neurons(self, sentence, top_k=5):
        """Ranks feed-forward hidden neurons by SMALLEST activation magnitude at the last position."""
        words, ids, cache = self._forward(sentence)
        h = cache["h"][-1]
        ranked = sorted(range(len(h)), key=lambda k: abs(h[k]))[:top_k]
        print(f"\nLeast active ffn neurons for '{sentence}' (last position):")
        for k in ranked:
            print(f"  neuron {k:3d}: activation={h[k]:.4f}")
        return ranked

    # ==================================================================
    # ATTENTION INSPECTOR
    # ==================================================================

    def attention_matrix(self, sentence):
        """Returns and prints the raw causal attention weight matrix for `sentence`."""
        words, ids, cache = self._forward(sentence)
        print(f"\nAttention matrix for '{sentence}' (rows=query, cols=key):")
        header = "        " + "".join(f"{w:>10s}" for w in words)
        print(header)
        for i, w in enumerate(words):
            row = "".join(f"{cache['attn_weights'][i][j]:10.4f}" for j in range(len(words)))
            print(f"{w:>8s}{row}")
        return cache["attn_weights"]

    def attention_heatmap_ascii(self, sentence):
        """ASCII density heatmap of the same attention matrix (darker = higher weight)."""
        words, ids, cache = self._forward(sentence)
        n = len(words)
        print(f"\nAttention heatmap for '{sentence}' (rows=query, cols=key):")
        print("        " + "".join(f"{w[:8]:>9s}" for w in words))
        for i, w in enumerate(words):
            row = "".join(f"    {ascii_density_char(cache['attn_weights'][i][j], 1.0)}    " for j in range(n))
            print(f"{w:>8s}{row}")
        print(f"  (density scale: '{_DENSITY_CHARS[0]}'=0.0  ...  '{_DENSITY_CHARS[-1]}'=1.0)")

    def attention_entropy(self, sentence):
        """
        Shannon entropy (bits) of each query position's attention
        distribution over its allowed (causal) keys. Low entropy = sharply
        focused attention; high entropy = spread out roughly uniformly.
        """
        words, ids, cache = self._forward(sentence)
        print(f"\nAttention entropy for '{sentence}':")
        results = []
        for i, w in enumerate(words):
            allowed = cache["attn_weights"][i][:i + 1]
            h = entropy_bits(allowed)
            max_h = math.log2(i + 1) if i > 0 else 0.0
            results.append(h)
            print(f"  pos {i} ({w:>10s}): entropy={h:.4f} bits  "
                  f"(max possible for {i + 1} option(s) = {max_h:.4f})")
        return results

    def average_attention(self):
        """
        Averages the attention matrix across every training example, grouped
        by sequence length (this dataset's sequences share a fixed template
        -- [Subject, 'capital', Object, <EOS>] -- so position index has a
        consistent structural meaning within each length group).
        """
        groups = {}
        for line in self.corpus:
            words = line.strip().split() + [self.tokenizer.EOS_TOKEN]
            ids = self.tokenizer.encode(words)
            cache = self.model.forward(ids)
            n = len(ids)
            groups.setdefault(n, []).append(cache["attn_weights"])

        for n, matrices in groups.items():
            avg = [[mean([m[i][j] for m in matrices]) for j in range(n)] for i in range(n)]
            print(f"\nAverage attention matrix over {len(matrices)} example(s) of length {n}:")
            for i in range(n):
                print("  " + " ".join(f"{avg[i][j]:7.4f}" for j in range(n)))
        return groups

    def highest_attention_pairs(self, top_k=5):
        """
        Ranks (query position, key position) structural pairs by average
        attention weight across the training corpus.
        """
        return self._ranked_attention_pairs(top_k, reverse=True)

    def lowest_attention_pairs(self, top_k=5):
        """Ranks (query position, key position) structural pairs by LOWEST average attention weight."""
        return self._ranked_attention_pairs(top_k, reverse=False)

    def _ranked_attention_pairs(self, top_k, reverse):
        groups = {}
        for line in self.corpus:
            words = line.strip().split() + [self.tokenizer.EOS_TOKEN]
            ids = self.tokenizer.encode(words)
            cache = self.model.forward(ids)
            n = len(ids)
            groups.setdefault(n, []).append(cache["attn_weights"])
        pairs = []
        for n, matrices in groups.items():
            for i in range(n):
                for j in range(i + 1):
                    avg_w = mean([m[i][j] for m in matrices])
                    pairs.append((n, i, j, avg_w))
        pairs.sort(key=lambda p: p[3], reverse=reverse)
        label = "highest" if reverse else "lowest"
        print(f"\n{label.capitalize()} average attention (query_pos <- key_pos), by structural position:")
        for n, i, j, w in pairs[:top_k]:
            print(f"  [len={n}] pos {i} <- pos {j}: avg weight = {w:.4f}")
        return pairs[:top_k]

    # ---- Counterfactual attention interventions -----------------------
    #
    # Attention weights are *derived* (softmax of Q.K), not free
    # parameters, so "editing" one means overriding the attention
    # output and re-running only the (unmodified) downstream math for
    # that one position. This is the standard "activation patching"
    # technique from interpretability research: the same primitive
    # functions the model itself uses (layer_norm_forward, mat_vec,
    # relu, softmax) are reused, just fed a counterfactual input.

    def _recompute_downstream_from_attn_out(self, cache, position_i, new_attn_out_i):
        """
        Given a forward-pass cache and a position, recomputes everything
        downstream of attn_out[position_i] (residual -> LN1 -> FFN ->
        residual -> LN2 -> output -> softmax) using the model's own,
        unmodified parameters and math functions. Returns the resulting
        (predicted_id, probs).
        """
        m = self.model
        e_i = cache["e"][position_i]
        r1_i = vec_add(e_i, new_attn_out_i)
        ln1_i, _ = layer_norm_forward(r1_i, m.gamma1, m.beta1)
        z1_i = vec_add(mat_vec(m.W1, ln1_i), m.b1)
        h_i = relu(z1_i)
        for idx in m.disabled_neurons.get("ffn", ()):
            if 0 <= idx < len(h_i):
                h_i[idx] = 0.0
        ff_i = vec_add(mat_vec(m.W2, h_i), m.b2)
        r2_i = vec_add(ln1_i, ff_i)
        ln2_i, _ = layer_norm_forward(r2_i, m.gamma2, m.beta2)
        logits_i = vec_add(mat_vec(m.Wout, ln2_i), m.bout)
        probs_i = softmax(logits_i)
        predicted_id = max(range(len(probs_i)), key=lambda k: probs_i[k])
        return predicted_id, probs_i

    def edit_attention_weight(self, sentence, query_pos, key_pos, new_weight):
        """
        Counterfactually forces attn_weights[query_pos][key_pos] = new_weight
        (renormalizing the remaining allowed weights so the row still sums
        to 1), recomputes the attention output for query_pos, and reports
        how the prediction from that position changes.
        """
        words, ids, cache = self._forward(sentence)
        original_weights = cache["attn_weights"][query_pos]
        n_allowed = query_pos + 1
        if not (0 <= key_pos < n_allowed):
            print(f"key_pos must be in 0..{n_allowed - 1} for query_pos={query_pos}.")
            return
        remaining = 1.0 - new_weight
        other_sum = sum(original_weights[j] for j in range(n_allowed) if j != key_pos)
        new_row = list(original_weights)
        for j in range(n_allowed):
            if j == key_pos:
                new_row[j] = new_weight
            elif other_sum > 1e-9:
                new_row[j] = original_weights[j] / other_sum * remaining
            else:
                new_row[j] = remaining / max(1, n_allowed - 1)

        new_attn_out = zeros_vector(D_MODEL)
        for j in range(n_allowed):
            new_attn_out = vec_add(new_attn_out, vec_scale(cache["v"][j], new_row[j]))

        original_pred = self._predicted_id_at(cache, query_pos)
        new_pred, new_probs = self._recompute_downstream_from_attn_out(cache, query_pos, new_attn_out)

        print(f"\nEditing attention: pos {query_pos} -> pos {key_pos} set to {new_weight:.3f}")
        print(f"  original weights: {[round(w, 4) for w in original_weights[:n_allowed]]}")
        print(f"  new weights     : {[round(w, 4) for w in new_row]}")
        print(f"  original prediction: '{self.tokenizer.id_to_token[original_pred]}'")
        print(f"  new prediction     : '{self.tokenizer.id_to_token[new_pred]}' "
              f"(p={new_probs[new_pred]:.4f})")

    def disable_attention_head(self, sentence, query_pos=None):
        """
        This model has a single attention head, so 'disabling the head'
        means forcing attn_out = 0 (the residual stream then carries only
        the embedding forward, with no attention contribution at all).
        Reports the effect on the prediction from every position, or just
        `query_pos` if given.
        """
        words, ids, cache = self._forward(sentence)
        positions = [query_pos] if query_pos is not None else range(len(words))
        print(f"\nDisabling the (only) attention head for '{sentence}':")
        for i in positions:
            original_pred = self._predicted_id_at(cache, i)
            new_pred, new_probs = self._recompute_downstream_from_attn_out(cache, i, zeros_vector(D_MODEL))
            print(f"  pos {i} ({words[i]:>10s}): "
                  f"'{self.tokenizer.id_to_token[original_pred]}' -> "
                  f"'{self.tokenizer.id_to_token[new_pred]}' (p={new_probs[new_pred]:.4f})")

    # ==================================================================
    # PREDICTION TRACE
    # ==================================================================

    def trace(self, sentence):
        """
        Full stage-by-stage trace of one sentence through the network:
        Sentence -> Tokens -> Embeddings -> Position Embeddings -> Query
        -> Key -> Value -> Attention Matrix -> Attention Output ->
        Residual -> LayerNorm -> Feed Forward -> Residual -> LayerNorm
        -> Output Scores -> Softmax -> Prediction.
        Nothing is summarized or hidden.
        """
        words, ids, cache = self._forward(sentence)
        n = len(words)
        m = self.model

        def show(label, vecs):
            print(f"\n{label}")
            for i in range(n):
                print(f"  pos {i} ({words[i]:>10s}): {[round(v, 4) for v in vecs[i]]}")

        print(f"\n===== TRACE =====\nSentence: '{sentence}'")
        print(f"Tokens  : {words}")
        print(f"Token IDs: {ids}")

        show("Embeddings (token embedding only, before position is added):",
             [m.token_embedding[t] for t in ids])
        show("Position Embeddings:", [m.positional_embedding[i] for i in range(n)])
        show("Embeddings + Position Embeddings (== input to attention):", cache["e"])
        show("Query:", cache["q"])
        show("Key:", cache["k"])
        show("Value:", cache["v"])

        print("\nAttention Matrix (rows=query, cols=key):")
        for i in range(n):
            print("  " + " ".join(f"{cache['attn_weights'][i][j]:7.4f}" for j in range(n)))

        show("Attention Output:", cache["attn_out"])
        show("Residual (embedding + attention output):", cache["r1"])
        show("LayerNorm (post-attention):", cache["ln1"])
        show("Feed Forward hidden activations:", cache["h"])
        show("Feed Forward output:", cache["ff"])
        show("Residual (LN1 + feed-forward output):", cache["r2"])
        show("LayerNorm (post-feed-forward):", cache["ln2"])
        show("Output Scores (logits):", cache["logits"])
        show("Softmax (probabilities):", cache["probs"])

        best_id = self._predicted_id_at(cache, n - 1)
        print(f"\nPrediction (from last position): "
              f"'{self.tokenizer.id_to_token[best_id]}' (p={cache['probs'][-1][best_id]:.4f})")
        return cache

    # ==================================================================
    # SINGLE-POSITION GRADIENTS
    # ==================================================================
    # The model's own backward() computes gradients of the AVERAGE loss
    # over every position of a training sequence -- useful for training,
    # but not for asking "what drove THIS ONE prediction". This helper
    # backpropagates from a single position's logits only, reusing the
    # exact same primitive functions (layer_norm_backward, mat_T_vec,
    # outer, relu_grad_mask, cross_entropy_and_grad) that the model's own
    # backward() is built from and that were validated against numerical
    # differentiation when genesis_micro_lm.py was written. It is
    # validated again below (see validate_single_position_gradients).
    # ==================================================================

    def _single_position_gradients(self, cache, position_i, target_id):
        """
        Backpropagates the cross-entropy loss at `position_i` (predicting
        `target_id`) back through that position's LayerNorm2/FFN/LayerNorm1
        stack, and through causal self-attention into every position
        j <= position_i that position_i attended to.

        Returns a dict with:
          d_e[j]      : gradient w.r.t. the embedding at position j
          d_h         : gradient w.r.t. ffn hidden activations at position_i
          d_weights   : gradient w.r.t. attention weights row at position_i
          d_scores    : gradient w.r.t. raw attention scores at position_i
          dWout, dbout, dW2, db2, dW1, db1, dWq, dbq : gradients local to position_i
          dWk[j], dbk[j], dWv[j], dbv[j]              : gradients from each key/value position j
          loss, probs : the loss value and softmax probabilities at position_i
        """
        m = self.model
        scale = 1.0 / math.sqrt(D_MODEL)
        i = position_i

        loss, probs, dlogits = cross_entropy_and_grad(cache["logits"][i], target_id)

        dWout = outer(dlogits, cache["ln2"][i])
        dbout = list(dlogits)
        d_ln2 = mat_T_vec(m.Wout, dlogits)

        dr2, dgamma2, dbeta2 = layer_norm_backward(d_ln2, m.gamma2, cache["ln2_cache"][i])
        d_ff = dr2
        d_ln1 = list(dr2)  # residual branch A

        dW2 = outer(d_ff, cache["h"][i])
        db2 = list(d_ff)
        dh = mat_T_vec(m.W2, d_ff)
        relu_mask = relu_grad_mask(cache["z1"][i])
        dz1 = [dh[k] * relu_mask[k] for k in range(D_FF)]
        dW1 = outer(dz1, cache["ln1"][i])
        db1 = list(dz1)
        d_ln1_from_ffn = mat_T_vec(m.W1, dz1)
        d_ln1 = vec_add(d_ln1, d_ln1_from_ffn)  # residual branch B added in

        dr1, dgamma1, dbeta1 = layer_norm_backward(d_ln1, m.gamma1, cache["ln1_cache"][i])
        d_e = {i: list(dr1)}          # residual branch A (embedding at i)
        d_attn_out = dr1              # residual branch B (attention output at i)

        weights_i = cache["attn_weights"][i]
        d_weights = zeros_vector(i + 1)
        d_v = {}
        for j in range(i + 1):
            d_v[j] = vec_scale(d_attn_out, weights_i[j])
            d_weights[j] = dot(d_attn_out, cache["v"][j])

        sum_w_dw = sum(weights_i[j] * d_weights[j] for j in range(i + 1))
        d_scores = [weights_i[j] * (d_weights[j] - sum_w_dw) for j in range(i + 1)]

        d_q = zeros_vector(D_MODEL)
        d_k = {}
        for j in range(i + 1):
            d_q = vec_add(d_q, vec_scale(cache["k"][j], d_scores[j] * scale))
            d_k[j] = vec_scale(cache["q"][i], d_scores[j] * scale)

        dWq = outer(d_q, cache["e"][i])
        dbq = list(d_q)
        d_e[i] = vec_add(d_e[i], mat_T_vec(m.Wq, d_q))

        dWk, dbk, dWv, dbv = {}, {}, {}, {}
        for j in range(i + 1):
            dWk[j] = outer(d_k[j], cache["e"][j])
            dbk[j] = list(d_k[j])
            dWv[j] = outer(d_v[j], cache["e"][j])
            dbv[j] = list(d_v[j])
            contribution = vec_add(mat_T_vec(m.Wk, d_k[j]), mat_T_vec(m.Wv, d_v[j]))
            d_e[j] = vec_add(d_e.get(j, zeros_vector(D_MODEL)), contribution)

        return {
            "loss": loss, "probs": probs,
            "d_e": d_e, "d_h": dh, "d_weights": d_weights, "d_scores": d_scores,
            "dWout": dWout, "dbout": dbout, "dW2": dW2, "db2": db2,
            "dW1": dW1, "db1": db1, "dWq": dWq, "dbq": dbq,
            "dWk": dWk, "dbk": dbk, "dWv": dWv, "dbv": dbv,
            "dgamma1": dgamma1, "dbeta1": dbeta1, "dgamma2": dgamma2, "dbeta2": dbeta2,
        }

    # ==================================================================
    # CONTRIBUTION ANALYSIS
    # ==================================================================
    # Ranks neurons, attention connections, embedding dimensions, and
    # weights by "gradient x activation" saliency: how much the model's
    # own top prediction would change (to first order) if that quantity
    # moved. See the METHODOLOGY NOTES at the top of this file.
    # ==================================================================

    def contribution_analysis(self, sentence, top_k=5):
        """
        For the model's own top prediction from the last position of
        `sentence`, ranks the feed-forward neurons, attention connections,
        embedding dimensions, and individual weights that most influenced
        it (gradient x activation saliency, and raw gradient for weights).
        """
        words, ids, cache = self._forward(sentence)
        i = len(ids) - 1
        predicted_id = self._predicted_id_at(cache, i)
        predicted_token = self.tokenizer.id_to_token[predicted_id]
        g = self._single_position_gradients(cache, i, predicted_id)

        print(f"\n===== Contribution analysis for '{sentence}' "
              f"(prediction: '{predicted_token}', p={g['probs'][predicted_id]:.4f}) =====")

        # ---- neurons (ffn hidden units at the predicting position) ----
        h = cache["h"][i]
        neuron_scores = [(k, g["d_h"][k] * h[k]) for k in range(D_FF)]
        neuron_scores.sort(key=lambda t: abs(t[1]), reverse=True)
        total = sum(abs(s) for _, s in neuron_scores) or 1.0
        print(f"\nTop {top_k} contributing ffn neurons (gradient x activation):")
        for k, s in neuron_scores[:top_k]:
            print(f"  neuron {k:3d}: score={s:+.5f} ({100 * abs(s) / total:.1f}% of ranked mass)")

        # ---- attention connections into the predicting position ----
        att_scores = [(j, g["d_weights"][j] * cache["attn_weights"][i][j]) for j in range(i + 1)]
        att_scores.sort(key=lambda t: abs(t[1]), reverse=True)
        print(f"\nAttention connections ranked by contribution (query pos {i}):")
        for j, s in att_scores:
            print(f"  <- pos {j} ({words[j]:>10s}): score={s:+.5f} "
                  f"(weight={cache['attn_weights'][i][j]:.4f})")

        # ---- embedding dimensions (at the predicting position) ----
        e_i = cache["e"][i]
        d_e_i = g["d_e"][i]
        dim_scores = [(d, d_e_i[d] * e_i[d]) for d in range(D_MODEL)]
        dim_scores.sort(key=lambda t: abs(t[1]), reverse=True)
        total_dim = sum(abs(s) for _, s in dim_scores) or 1.0
        print(f"\nTop {top_k} contributing embedding dimensions (position {i}, '{words[i]}'):")
        for d, s in dim_scores[:top_k]:
            print(f"  dim {d:3d}: score={s:+.5f} ({100 * abs(s) / total_dim:.1f}% of ranked mass)")

        # ---- individual weights (largest gradient magnitude) ----
        weight_entries = []
        for r in range(len(g["dWout"])):
            for c in range(D_MODEL):
                weight_entries.append(("Wout", r, c, g["dWout"][r][c]))
        for r in range(D_FF):
            for c in range(D_MODEL):
                weight_entries.append(("W1", r, c, g["dW1"][r][c]))
        for r in range(D_MODEL):
            for c in range(D_FF):
                weight_entries.append(("W2", r, c, g["dW2"][r][c]))
        for r in range(D_MODEL):
            for c in range(D_MODEL):
                weight_entries.append(("Wq", r, c, g["dWq"][r][c]))
        wk_total = [[sum(g["dWk"][j][r][c] for j in g["dWk"]) for c in range(D_MODEL)] for r in range(D_MODEL)]
        wv_total = [[sum(g["dWv"][j][r][c] for j in g["dWv"]) for c in range(D_MODEL)] for r in range(D_MODEL)]
        for r in range(D_MODEL):
            for c in range(D_MODEL):
                weight_entries.append(("Wk", r, c, wk_total[r][c]))
                weight_entries.append(("Wv", r, c, wv_total[r][c]))
        weight_entries.sort(key=lambda e: abs(e[3]), reverse=True)
        print(f"\nTop {top_k} weights by gradient magnitude "
              f"(most influential on this specific prediction):")
        for name, r, c, gr in weight_entries[:top_k]:
            print(f"  {name:5s}[{r:3d}][{c:3d}]: gradient={gr:+.5f}")

        return {
            "predicted_token": predicted_token,
            "neurons": neuron_scores, "attention": att_scores,
            "embedding_dims": dim_scores, "weights": weight_entries,
        }

    # ==================================================================
    # WEIGHT IMPORTANCE (perturbation analysis)
    # ==================================================================
    # A model-agnostic complement to gradient-based saliency: actually
    # change one weight, re-run inference, measure the real output
    # difference, then restore. Slower (one forward pass per weight
    # tested) but exact rather than a linear approximation.
    # ==================================================================

    def weight_importance(self, sentence, layer=None, sample_size=60, delta=0.5, top_k=10):
        """
        Perturbation algorithm:
            original prediction -> change one weight by `delta` ->
            predict again -> measure output difference -> restore weight
            -> repeat for a sample of weights.

        Ranks the tested weights by how much they change the predicted
        probability distribution (measured as total-variation distance).
        `sample_size` bounds the number of weights tested (testing every
        weight in a large layer would mean hundreds of forward passes);
        pass `layer` to scope the sample to one weight matrix.
        """
        words, ids, cache = self._forward(sentence)
        i = len(ids) - 1
        original_probs = cache["probs"][i]

        registry = self._weight_registry()
        candidates = []
        names = [layer] if layer else list(registry.keys())
        for name in names:
            if name not in registry:
                print(f"Unknown layer '{name}'.")
                return
            W = registry[name]
            for r in range(len(W)):
                for c in range(len(W[0])):
                    candidates.append((name, r, c))
        if len(candidates) > sample_size:
            candidates = random.sample(candidates, sample_size)

        results = []
        for name, r, c in candidates:
            W = registry[name]
            original_value = W[r][c]
            W[r][c] = original_value + delta
            _, ids2, cache2 = self._forward(sentence)
            new_probs = cache2["probs"][i]
            W[r][c] = original_value  # restore immediately
            tv_distance = 0.5 * sum(abs(p - q) for p, q in zip(original_probs, new_probs))
            results.append((name, r, c, tv_distance))

        results.sort(key=lambda t: t[3], reverse=True)
        layer_note = f", layer={layer}" if layer else ""
        print(f"\nWeight importance for '{sentence}' "
              f"(perturbation = +{delta}, {len(candidates)} weight(s) tested{layer_note}):")
        print(f"\nMost influential:")
        for name, r, c, tv in results[:top_k]:
            print(f"  {name:5s}[{r:3d}][{c:3d}]: output shift = {tv:.5f}")
        print(f"\nLeast influential:")
        for name, r, c, tv in results[-top_k:]:
            print(f"  {name:5s}[{r:3d}][{c:3d}]: output shift = {tv:.5f}")
        return results

    # ==================================================================
    # KNOWLEDGE LOCALIZATION
    # ==================================================================

    def knowledge_localization_report(self, prompt, expected_token, top_k=8):
        """
        Where is the fact "`prompt` -> `expected_token`" stored?  Runs four
        ablation experiments -- delete one ffn neuron, delete one
        embedding dimension (globally), delete one whole layer, delete
        one attention connection -- and measures the effect on the
        model's confidence in `expected_token` each time. Everything
        reported here is a directly measured prediction change; nothing
        is inferred beyond that.
        """
        words, ids, cache = self._forward(prompt)
        i = len(ids) - 1
        if expected_token not in self.tokenizer.token_to_id:
            print(f"'{expected_token}' is not in the vocabulary.")
            return
        expected_id = self.tokenizer.token_to_id[expected_token]
        baseline_conf = cache["probs"][i][expected_id]
        print(f"\n===== Knowledge localization: '{prompt}' -> '{expected_token}' =====")
        print(f"Baseline confidence in '{expected_token}': {baseline_conf:.4f}")

        # ---- 1. delete one ffn neuron at a time ----
        neuron_impacts = []
        for k in range(D_FF):
            self.model.disable_neuron("ffn", k)
            _, _, c2 = self._forward(prompt)
            conf = c2["probs"][i][expected_id]
            self.model.enable_neuron("ffn", k)
            neuron_impacts.append((k, baseline_conf - conf))
        neuron_impacts.sort(key=lambda t: abs(t[1]), reverse=True)
        print(f"\n[1] Deleting one ffn neuron at a time -- top {top_k} by confidence drop:")
        for k, drop in neuron_impacts[:top_k]:
            print(f"  neuron {k:3d}: confidence drop = {drop:+.4f}")

        # ---- 2. delete one embedding dimension at a time (global) ----
        dim_impacts = []
        for d in range(D_MODEL):
            saved_tok = [row[d] for row in self.model.token_embedding]
            saved_pos = [row[d] for row in self.model.positional_embedding]
            for row in self.model.token_embedding:
                row[d] = 0.0
            for row in self.model.positional_embedding:
                row[d] = 0.0
            _, _, c2 = self._forward(prompt)
            conf = c2["probs"][i][expected_id]
            for row, v in zip(self.model.token_embedding, saved_tok):
                row[d] = v
            for row, v in zip(self.model.positional_embedding, saved_pos):
                row[d] = v
            dim_impacts.append((d, baseline_conf - conf))
        dim_impacts.sort(key=lambda t: abs(t[1]), reverse=True)
        print(f"\n[2] Deleting one embedding dimension at a time (all tokens) -- ranked:")
        for d, drop in dim_impacts[:top_k]:
            print(f"  dimension {d:3d}: confidence drop = {drop:+.4f}")

        # ---- 3. delete one whole layer at a time ----
        layer_impacts = []
        for name in self._weight_registry():
            self.model.zero_layer(name)
            _, _, c2 = self._forward(prompt)
            conf = c2["probs"][i][expected_id]
            self.model.restore_layer(name)
            layer_impacts.append((name, baseline_conf - conf))
        layer_impacts.sort(key=lambda t: abs(t[1]), reverse=True)
        print(f"\n[3] Deleting one whole layer at a time -- ranked:")
        for name, drop in layer_impacts:
            print(f"  {name:5s}: confidence drop = {drop:+.4f}")

        # ---- 4. delete one attention connection at a time ----
        conn_impacts = []
        for j in range(i + 1):
            _, new_probs = self._recompute_downstream_from_attn_out(
                cache, i, self._attn_out_without_key(cache, i, j))
            conf = new_probs[expected_id]
            conn_impacts.append((j, baseline_conf - conf))
        conn_impacts.sort(key=lambda t: abs(t[1]), reverse=True)
        print(f"\n[4] Deleting one attention connection (pos {i} <- pos j) at a time:")
        for j, drop in conn_impacts:
            print(f"  <- pos {j} ({words[j]:>10s}): confidence drop = {drop:+.4f}")

        # ---- honest summary, not a guess ----
        # Compare the single largest measured effect from each experiment
        # type; report which components the fact actually depends on
        # rather than assuming any one category (e.g. ffn neurons) must
        # be where "knowledge" lives.
        print("\n[Summary]")
        MIN_EFFECT = 0.05  # below this, a confidence drop is treated as noise-level, not a real dependency
        categories = {
            "a single ffn neuron": abs(neuron_impacts[0][1]) if neuron_impacts else 0.0,
            "a single embedding dimension": abs(dim_impacts[0][1]) if dim_impacts else 0.0,
            "a single weight layer": abs(layer_impacts[0][1]) if layer_impacts else 0.0,
            "a single attention connection": abs(conn_impacts[0][1]) if conn_impacts else 0.0,
        }
        dependent_on = {k: v for k, v in categories.items() if v >= MIN_EFFECT}
        if not dependent_on:
            print(f"  No single component tested produced a confidence drop >= {MIN_EFFECT}; "
                  f"this data does not localize the fact to any single tested component. Unknown.")
        else:
            ranked = sorted(dependent_on.items(), key=lambda t: t[1], reverse=True)
            print("  Measurable dependencies found (confidence drop when removed):")
            for name, drop in ranked:
                print(f"    - {name}: {drop:.4f}")
            if len(ranked) == 1 or ranked[0][1] > 3 * ranked[1][1]:
                print(f"  The prediction depends overwhelmingly on {ranked[0][0]}; "
                      f"the other tested categories showed little to no individual effect.")
            else:
                print("  The prediction depends on more than one of these categories at "
                      "comparable magnitude, i.e. it is measurably distributed across them "
                      "rather than localized to one.")

        return {
            "neurons": neuron_impacts, "dimensions": dim_impacts,
            "layers": layer_impacts, "connections": conn_impacts,
        }

    def _attn_out_without_key(self, cache, position_i, excluded_j):
        """Recomputes attn_out at position_i with key position excluded_j's weight zeroed and the rest renormalized."""
        weights_i = cache["attn_weights"][position_i]
        n_allowed = position_i + 1
        remaining_sum = sum(weights_i[j] for j in range(n_allowed) if j != excluded_j)
        new_attn_out = zeros_vector(D_MODEL)
        for j in range(n_allowed):
            if j == excluded_j:
                continue
            w = weights_i[j] / remaining_sum if remaining_sum > 1e-9 else 1.0 / max(1, n_allowed - 1)
            new_attn_out = vec_add(new_attn_out, vec_scale(cache["v"][j], w))
        return new_attn_out

    # ==================================================================
    # CIRCUIT DISCOVERY
    # ==================================================================

    def circuit_discovery(self, sentence, top_k=3):
        """
        Traces the strongest single computational path for the model's
        top prediction. Honest architectural note: this model has one
        hidden feed-forward layer, so there is no multi-hop neuron chain
        to find inside it -- the real path is one hop:
            embedding dimension -> hidden neuron -> output dimension -> logit
        This function finds the strongest instance of that path, using
        weight x activation magnitude at each edge (an exact decomposition
        of each linear stage, not an approximation).
        """
        words, ids, cache = self._forward(sentence)
        i = len(ids) - 1
        predicted_id = self._predicted_id_at(cache, i)
        predicted_token = self.tokenizer.id_to_token[predicted_id]
        m = self.model

        print(f"\n===== Circuit discovery for '{sentence}' -> '{predicted_token}' =====")

        # Edge 1: ln1 dimension -> hidden neuron (via W1), exact decomposition of z1[k]
        ln1_i = cache["ln1"][i]
        h_i = cache["h"][i]
        edge1 = []  # (dim, neuron, contribution to z1[neuron])
        for k in range(D_FF):
            if h_i[k] == 0.0:
                continue  # neuron did not fire; no contribution flows through it
            for d in range(D_MODEL):
                edge1.append((d, k, m.W1[k][d] * ln1_i[d]))
        edge1.sort(key=lambda e: abs(e[2]), reverse=True)

        # Edge 2: hidden neuron -> ff output dimension (via W2), exact decomposition of ff[d]
        edge2 = []
        for d in range(D_MODEL):
            for k in range(D_FF):
                if h_i[k] == 0.0:
                    continue
                edge2.append((k, d, m.W2[d][k] * h_i[k]))
        edge2.sort(key=lambda e: abs(e[2]), reverse=True)

        # Edge 3: ln2 dimension -> predicted logit (via Wout), exact decomposition of logits[predicted_id]
        ln2_i = cache["ln2"][i]
        edge3 = [(d, m.Wout[predicted_id][d] * ln2_i[d]) for d in range(D_MODEL)]
        edge3.sort(key=lambda e: abs(e[1]), reverse=True)

        print(f"\nStrongest embedding-dim -> hidden-neuron edges (top {top_k}):")
        for d, k, v in edge1[:top_k]:
            print(f"  ln1[dim {d}] -> ffn neuron {k}: contribution={v:+.5f}")

        print(f"\nStrongest hidden-neuron -> ff-output-dim edges (top {top_k}):")
        for k, d, v in edge2[:top_k]:
            print(f"  ffn neuron {k} -> ff[dim {d}]: contribution={v:+.5f}")

        print(f"\nStrongest ln2-dim -> predicted-logit edges (top {top_k}, exact decomposition):")
        for d, v in edge3[:top_k]:
            print(f"  ln2[dim {d}] -> logit['{predicted_token}']: contribution={v:+.5f}")

        if edge1 and edge2 and edge3:
            top_neuron_via_edge3 = edge2[0][0]
            print(f"\nSuggested strongest single path (chaining the top edge at each hop):")
            print(f"  embedding dim {edge1[0][0]} -> ffn neuron {edge1[0][1]} "
                  f"-> ff dim {edge2[0][1]} -> logit['{predicted_token}'] "
                  f"(via ln2 dim {edge3[0][0]})")
            print("  Note: LayerNorm mixes all dimensions together between these stages, "
                  "so this chain is a description of the strongest edge at each hop, "
                  "not a claim that the path is isolated from the rest of the network.")

        return {"edge1": edge1, "edge2": edge2, "edge3": edge3}

    # ==================================================================
    # KNOWLEDGE EDITING
    # ==================================================================

    def _ensure_token_in_vocab(self, token):
        """
        If `token` was never seen in the training corpus, adds it as a new
        vocabulary entry: a fresh (randomly initialised, untrained) token
        embedding and a fresh output-layer row, using the exact same
        initialisation function (random_vector) the model used for every
        other parameter. Needed because replace_fact() may be asked to
        introduce a fact about a word the model has never produced before
        (e.g. "Mumbai" is not a capital in the training corpus).
        """
        if token in self.tokenizer.token_to_id:
            return self.tokenizer.token_to_id[token]
        new_id = self.tokenizer.vocab_size
        self.tokenizer.token_to_id[token] = new_id
        self.tokenizer.id_to_token[new_id] = token
        self.model.vocab_size += 1
        self.model.token_embedding.append(random_vector(D_MODEL))
        self.model.Wout.append(random_vector(D_MODEL))
        self.model.bout.append(0.0)
        print(f"  [vocab] '{token}' was not in the vocabulary; added as new token id {new_id} "
              f"(fresh, untrained embedding + output row).")
        return new_id

    def replace_fact(self, subject, old_object, new_object, template="{subject} capital",
                      max_steps=200, lr=0.3):
        """
        Edits the stored fact "`subject` -> `old_object`" to instead
        predict `new_object`, WITHOUT calling the model's train() method.
        `new_object` does not need to already exist in the vocabulary --
        if it doesn't, it is added first (see _ensure_token_in_vocab).

        Method: a minimal targeted edit restricted to the output layer
        only (Wout/bout rows for old_object and new_object). Using the
        model's own validated softmax + cross-entropy gradient
        (cross_entropy_and_grad), it repeatedly nudges Wout[new_object]
        up and Wout[old_object] down along the current ln2 direction for
        this specific prompt, until the prediction flips or max_steps is
        reached. This is a real (if crude) instance of "locate-and-edit"
        knowledge editing -- no other layer is touched.

        Then re-runs every example in the training corpus and reports
        every prediction that changed as a side effect.
        """
        self._ensure_token_in_vocab(new_object)
        if old_object not in self.tokenizer.token_to_id:
            print(f"'{old_object}' is not in the vocabulary.")
            return
        prompt = template.format(subject=subject)
        old_id = self.tokenizer.token_to_id[old_object]
        new_id = self.tokenizer.token_to_id[new_object]
        m = self.model

        if self._output_layer_backup is None:
            self._output_layer_backup = (copy.deepcopy(m.Wout), copy.deepcopy(m.bout))

        print(f"\n===== replace_fact: '{prompt}' -> '{new_object}' (was '{old_object}') =====")

        baseline_predictions = self._all_prompt_predictions()

        words, ids, cache = self._forward(prompt)
        i = len(ids) - 1
        before_pred = self.tokenizer.id_to_token[self._predicted_id_at(cache, i)]
        print(f"Before editing: '{prompt}' -> '{before_pred}'")

        steps_taken = 0
        for step in range(max_steps):
            _, _, cache = self._forward(prompt)
            logits_i = cache["logits"][i]
            probs_i = softmax(logits_i)
            steps_taken = step + 1
            if max(range(len(probs_i)), key=lambda k: probs_i[k]) == new_id:
                break
            _, _, dlogits = cross_entropy_and_grad(logits_i, new_id)
            ln2_i = cache["ln2"][i]
            d_wout_new = vec_scale(ln2_i, dlogits[new_id])
            d_wout_old = vec_scale(ln2_i, dlogits[old_id])
            for d in range(D_MODEL):
                m.Wout[new_id][d] -= lr * d_wout_new[d]
                m.Wout[old_id][d] -= lr * d_wout_old[d]
            m.bout[new_id] -= lr * dlogits[new_id]
            m.bout[old_id] -= lr * dlogits[old_id]

        _, _, cache_after = self._forward(prompt)
        after_pred_id = self._predicted_id_at(cache_after, i)
        after_pred = self.tokenizer.id_to_token[after_pred_id]
        print(f"After editing ({steps_taken} step(s)): '{prompt}' -> '{after_pred}' "
              f"(p={cache_after['probs'][i][after_pred_id]:.4f})")

        print("\nSide effects (every training prompt whose prediction changed):")
        after_predictions = self._all_prompt_predictions()
        changed = False
        for p in baseline_predictions:
            if baseline_predictions[p] != after_predictions[p]:
                changed = True
                print(f"  '{p}': '{baseline_predictions[p]}' -> '{after_predictions[p]}'")
        if not changed:
            print("  (none -- every other training prompt still predicts the same token)")

    def _all_prompt_predictions(self):
        """Runs predict() on every training example's 2-token prompt; returns {prompt: prediction}."""
        results = {}
        for line in self.corpus:
            parts = line.strip().split()
            prompt = " ".join(parts[:2])
            results[prompt] = self.model.predict(prompt)
        return results

    def restore_output_layer(self):
        """Undoes replace_fact() by restoring Wout/bout to their state before any edit."""
        if self._output_layer_backup is None:
            print("No output-layer backup recorded (replace_fact has not been called).")
            return
        self.model.Wout, self.model.bout = copy.deepcopy(self._output_layer_backup[0]), copy.deepcopy(self._output_layer_backup[1])
        self._output_layer_backup = None
        print("Output layer (Wout, bout) restored to pre-edit state.")

    # ==================================================================
    # LAYER EXPERIMENTS
    # ==================================================================
    # A single backup store shared by all four operations below, distinct
    # from the model's own zero_layer()/restore_layer() (which this
    # console does not use here, to keep one consistent undo path for
    # zero/noise/scale/duplicate).
    # ==================================================================

    def zero_layer(self, layer):
        """Zeroes every weight in `layer` (backed up for restore_layer)."""
        registry = self._weight_registry()
        if layer not in registry:
            print(f"Unknown layer '{layer}'.")
            return
        if layer not in self._layer_backups:
            self._layer_backups[layer] = copy.deepcopy(registry[layer])
        W = registry[layer]
        for row in W:
            for j in range(len(row)):
                row[j] = 0.0
        print(f"Layer '{layer}' zeroed.")

    def noise_layer(self, layer, std=0.1):
        """Adds Gaussian noise (mean 0, given std) to every weight in `layer`."""
        registry = self._weight_registry()
        if layer not in registry:
            print(f"Unknown layer '{layer}'.")
            return
        if layer not in self._layer_backups:
            self._layer_backups[layer] = copy.deepcopy(registry[layer])
        W = registry[layer]
        for row in W:
            for j in range(len(row)):
                row[j] += random.gauss(0.0, std)
        print(f"Layer '{layer}' perturbed with Gaussian noise (std={std}).")

    def scale_layer(self, layer, factor):
        """Multiplies every weight in `layer` by `factor`."""
        registry = self._weight_registry()
        if layer not in registry:
            print(f"Unknown layer '{layer}'.")
            return
        if layer not in self._layer_backups:
            self._layer_backups[layer] = copy.deepcopy(registry[layer])
        W = registry[layer]
        for row in W:
            for j in range(len(row)):
                row[j] *= factor
        print(f"Layer '{layer}' scaled by {factor}.")

    def duplicate_layer(self, source, target):
        """Overwrites `target`'s weights with a copy of `source`'s (requires identical shape)."""
        registry = self._weight_registry()
        if source not in registry or target not in registry:
            print(f"Unknown layer name(s). Known layers: {list(registry.keys())}")
            return
        Ws, Wt = registry[source], registry[target]
        if len(Ws) != len(Wt) or len(Ws[0]) != len(Wt[0]):
            print(f"Shape mismatch: {source} is {len(Ws)}x{len(Ws[0])}, "
                  f"{target} is {len(Wt)}x{len(Wt[0])}. Cannot duplicate.")
            return
        if target not in self._layer_backups:
            self._layer_backups[target] = copy.deepcopy(Wt)
        for i in range(len(Wt)):
            for j in range(len(Wt[0])):
                Wt[i][j] = Ws[i][j]
        print(f"Layer '{target}' overwritten with a copy of '{source}'.")

    def restore_layer(self, layer):
        """Restores a layer after zero_layer / noise_layer / scale_layer / duplicate_layer."""
        if layer not in self._layer_backups:
            print(f"No layer-experiment backup recorded for '{layer}'.")
            return
        backup = self._layer_backups.pop(layer)
        W = self._weight_registry()[layer]
        # Mutate the model's actual weight matrix in place -- reassigning
        # registry[layer] itself would only rebind a throwaway dict entry
        # from _weight_registry(), not the model's real attribute.
        for i in range(len(W)):
            for j in range(len(W[0])):
                W[i][j] = backup[i][j]
        print(f"Layer '{layer}' restored.")

    def compare_layer_experiment(self, sentence, layer, operation, **kwargs):
        """
        Runs one of zero/noise/scale/duplicate_layer on `layer`, compares
        the prediction before and after, then restores automatically.
        `operation` is one of 'zero', 'noise', 'scale', 'duplicate'.
        """
        before = self.model.predict(sentence)
        if operation == "zero":
            self.zero_layer(layer)
        elif operation == "noise":
            self.noise_layer(layer, **kwargs)
        elif operation == "scale":
            self.scale_layer(layer, **kwargs)
        elif operation == "duplicate":
            self.duplicate_layer(kwargs.get("source"), layer)
        else:
            print(f"Unknown operation '{operation}'.")
            return
        after = self.model.predict(sentence)
        self.restore_layer(layer)
        print(f"\n'{sentence}': before='{before}'  after {operation}('{layer}')='{after}'  (restored)")

    # ==================================================================
    # EMBEDDING EXPERIMENTS
    # ==================================================================

    def _backup_full_embedding(self, token):
        if token not in self._embedding_backups:
            tid = self.tokenizer.token_to_id[token]
            self._embedding_backups[token] = list(self.model.token_embedding[tid])

    def swap_embeddings(self, token1, token2):
        """Swaps the embedding vectors of two tokens (backed up for restore_embedding)."""
        if token1 not in self.tokenizer.token_to_id or token2 not in self.tokenizer.token_to_id:
            print("Both tokens must be in the vocabulary.")
            return
        self._backup_full_embedding(token1)
        self._backup_full_embedding(token2)
        id1, id2 = self.tokenizer.token_to_id[token1], self.tokenizer.token_to_id[token2]
        self.model.token_embedding[id1], self.model.token_embedding[id2] = \
            self.model.token_embedding[id2], self.model.token_embedding[id1]
        print(f"Swapped embeddings of '{token1}' and '{token2}'.")

    def average_embeddings(self, token1, token2):
        """Replaces BOTH tokens' embeddings with their elementwise average (backed up)."""
        if token1 not in self.tokenizer.token_to_id or token2 not in self.tokenizer.token_to_id:
            print("Both tokens must be in the vocabulary.")
            return
        self._backup_full_embedding(token1)
        self._backup_full_embedding(token2)
        id1, id2 = self.tokenizer.token_to_id[token1], self.tokenizer.token_to_id[token2]
        avg = vec_scale(vec_add(self.model.token_embedding[id1], self.model.token_embedding[id2]), 0.5)
        self.model.token_embedding[id1] = list(avg)
        self.model.token_embedding[id2] = list(avg)
        print(f"'{token1}' and '{token2}' embeddings both set to their average.")

    def remove_embedding_dimension(self, token, dimension):
        """Zeroes one dimension of one token's embedding (backed up)."""
        if token not in self.tokenizer.token_to_id:
            print(f"'{token}' is not in the vocabulary.")
            return
        self._backup_full_embedding(token)
        tid = self.tokenizer.token_to_id[token]
        self.model.token_embedding[tid][dimension] = 0.0
        print(f"embedding['{token}'][{dimension}] set to 0.")

    def scale_embedding_dimension(self, token, dimension, factor):
        """Multiplies one dimension of one token's embedding by `factor` (backed up)."""
        if token not in self.tokenizer.token_to_id:
            print(f"'{token}' is not in the vocabulary.")
            return
        self._backup_full_embedding(token)
        tid = self.tokenizer.token_to_id[token]
        self.model.token_embedding[tid][dimension] *= factor
        print(f"embedding['{token}'][{dimension}] scaled by {factor}.")

    def rotate_embedding_space(self, dim_a, dim_b, degrees):
        """
        Applies a 2D rotation by `degrees` to dimensions (dim_a, dim_b) of
        EVERY token embedding -- a global change of basis, not specific to
        one token. Tests whether the model's predictions depend on the
        absolute orientation of that 2D subspace or only on some rotation-
        invariant property of it. No backup is kept for the whole table;
        call rotate_embedding_space(dim_a, dim_b, -degrees) to undo.
        """
        theta = math.radians(degrees)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        for vec in self.model.token_embedding:
            a, b = vec[dim_a], vec[dim_b]
            vec[dim_a] = a * cos_t - b * sin_t
            vec[dim_b] = a * sin_t + b * cos_t
        print(f"Rotated dimensions ({dim_a}, {dim_b}) of every token embedding by {degrees} degrees. "
              f"Call rotate_embedding_space({dim_a}, {dim_b}, {-degrees}) to undo.")

    # ==================================================================
    # GRADIENT RESEARCH
    # ==================================================================
    # Reuses the model's own, unmodified forward()/backward() over the
    # whole training corpus (exactly what gradient_report() already does
    # internally) but keeps the raw per-weight gradients around so we can
    # rank and visualise them, not just print summary statistics.
    # ==================================================================

    def _accumulate_corpus_gradients(self):
        examples = self.model._prepare_training_examples(self.corpus)
        accum = self.model._zero_grads()
        for token_ids, targets in examples:
            cache = self.model.forward(token_ids)
            grads, _, _ = self.model.backward(cache, targets)
            for key in accum:
                if key in ("token_embedding", "positional_embedding"):
                    for i in range(len(accum[key])):
                        for d in range(len(accum[key][i])):
                            accum[key][i][d] += grads[key][i][d]
                elif isinstance(accum[key][0], list):
                    for i in range(len(accum[key])):
                        for j in range(len(accum[key][i])):
                            accum[key][i][j] += grads[key][i][j]
                else:
                    for i in range(len(accum[key])):
                        accum[key][i] += grads[key][i]
        return accum

    def gradient_statistics(self):
        """Delegates to the model's own (unmodified) gradient_report()."""
        self.model.gradient_report(self.corpus)

    def _flatten_weight_gradients(self, accum):
        flat = []
        for name in self._weight_registry():
            for i, row in enumerate(accum[name]):
                for j, v in enumerate(row):
                    flat.append((name, i, j, v))
        return flat

    def largest_gradients(self, top_k=10):
        """Top-k weight gradients by magnitude, summed over the whole training corpus."""
        accum = self._accumulate_corpus_gradients()
        flat = sorted(self._flatten_weight_gradients(accum), key=lambda e: abs(e[3]), reverse=True)[:top_k]
        print(f"\nTop {top_k} largest gradients (summed over the training corpus):")
        for name, i, j, v in flat:
            print(f"  {name:5s}[{i:3d}][{j:3d}]: gradient={v:+.6f}")
        return flat

    def smallest_gradients(self, top_k=10):
        """Bottom-k weight gradients by magnitude, summed over the whole training corpus."""
        accum = self._accumulate_corpus_gradients()
        flat = sorted(self._flatten_weight_gradients(accum), key=lambda e: abs(e[3]))[:top_k]
        print(f"\nTop {top_k} smallest gradients (summed over the training corpus):")
        for name, i, j, v in flat:
            print(f"  {name:5s}[{i:3d}][{j:3d}]: gradient={v:+.6f}")
        return flat

    def gradient_norm(self):
        """L2 norm of the full concatenated weight-gradient vector, over the training corpus."""
        accum = self._accumulate_corpus_gradients()
        flat = [v for _, _, _, v in self._flatten_weight_gradients(accum)]
        norm = vector_norm(flat)
        print(f"\nOverall gradient L2 norm (weights only, summed over corpus): {norm:.6f}")
        return norm

    def gradient_heatmap_ascii(self):
        """ASCII bar chart of mean |gradient| per layer."""
        accum = self._accumulate_corpus_gradients()
        print("\nGradient magnitude by layer (mean |gradient|):")
        means = {}
        for name in self._weight_registry():
            flat = [v for row in accum[name] for v in row]
            means[name] = mean([abs(v) for v in flat])
        max_mean = max(means.values()) or 1.0
        for name, m in means.items():
            print(f"  {name:5s} | {ascii_bar(m, max_mean, width=30)} {m:.6f}")

    # ==================================================================
    # ACTIVATION RESEARCH
    # ==================================================================

    def activation_profile(self, sentence):
        """
        For `sentence`, reports every ffn hidden activation, every layer
        activation (ln1/ln2), average activation, maximum activation,
        variance, and sparsity (fraction of ReLU units exactly at zero).
        """
        words, ids, cache = self._forward(sentence)
        print(f"\n===== Activation profile: '{sentence}' =====")
        all_h = [v for h in cache["h"] for v in h]
        print(f"\nFeed-forward hidden activations (all positions, {len(all_h)} values):")
        print(f"  mean={mean(all_h):.4f}  max={max(all_h):.4f}  variance={variance(all_h):.4f}")
        sparsity = sum(1 for v in all_h if v == 0.0) / len(all_h)
        print(f"  sparsity (fraction exactly zero): {sparsity * 100:.1f}%")

        for label, layer_vals in (("ln1 (post-attention)", cache["ln1"]),
                                   ("ln2 (post-feed-forward)", cache["ln2"])):
            flat = [v for vec in layer_vals for v in vec]
            print(f"\n{label} activations:")
            print(f"  mean={mean(flat):.4f}  max={max(flat, key=abs):.4f}  variance={variance(flat):.4f}")

        print("\nPer-position ffn hidden activation bars (top neuron per position):")
        for i, w in enumerate(words):
            h = cache["h"][i]
            top = max(range(len(h)), key=lambda k: h[k])
            print(f"  pos {i} ({w:>10s}) neuron {top:3d}: {ascii_bar(h[top], max(all_h) or 1.0, width=20)} {h[top]:.3f}")

        return {"h": cache["h"], "ln1": cache["ln1"], "ln2": cache["ln2"], "sparsity": sparsity}

    # ==================================================================
    # DATASET COVERAGE
    # ==================================================================

    def dataset_coverage_report(self, run_generalization_test=True, epochs=400, lr=0.15):
        """
        For every training example, reports:
          - confidence: the CURRENT model's probability for the true
            capital, given the country + 'capital' prompt
          - prediction entropy: entropy (bits) of the full output
            distribution at that position

        If `run_generalization_test` is True, also runs an honest
        leave-one-out experiment for every example: train a FRESH model
        (using the model's own, unmodified Tokenizer/GenesisMicroLM/
        train()) on the corpus with that one example removed, then check
        whether the held-out fact is still predicted correctly. Since
        country-capital pairs are arbitrary (no shared pattern links a
        country's name to its capital's name), a model that has not seen
        an example has no principled way to infer it -- so this is a
        genuine test of memorization vs. generalization, not just a
        formality. This retrains len(corpus) fresh models, so it is the
        slowest report in this console.
        """
        print("\n===== Dataset coverage: confidence and entropy (current model) =====")
        for line in self.corpus:
            parts = line.strip().split()
            prompt, target = " ".join(parts[:2]), parts[2]
            words, ids, cache = self._forward(prompt)
            i = len(ids) - 1
            target_id = self.tokenizer.token_to_id[target]
            conf = cache["probs"][i][target_id]
            ent = entropy_bits(cache["probs"][i])
            print(f"  {prompt:20s} -> {target:12s}  confidence={conf:.4f}  entropy={ent:.4f} bits")

        if not run_generalization_test:
            return

        print("\n===== Leave-one-out generalization test =====")
        print("(retraining a fresh model per example -- this takes a little while)")
        results = []
        for held_out_line in self.corpus:
            reduced_corpus = [l for l in self.corpus if l != held_out_line]
            tokenizer = Tokenizer()
            tokenizer.build_vocabulary(self.corpus)  # keep the full vocab so the held-out word is scoreable
            temp_model = GenesisMicroLM(tokenizer)
            temp_model.train(reduced_corpus, epochs=epochs, lr=lr, print_every=epochs + 1)
            parts = held_out_line.strip().split()
            prompt, target = " ".join(parts[:2]), parts[2]
            prediction = temp_model.predict(prompt)
            generalized = (prediction.strip() == target)
            results.append((prompt, target, prediction, generalized))
            status = "GENERALIZED" if generalized else "memorized-only (not inferred)"
            print(f"  held out '{prompt}' -> '{target}': predicted '{prediction}'  [{status}]")

        n_generalized = sum(1 for _, _, _, g in results if g)
        print(f"\n{n_generalized}/{len(results)} held-out facts were correctly predicted without "
              f"having been trained on. Country-capital pairs have no shared naming pattern, so a "
              f"low number here is expected and indicates the facts are memorized rather than "
              f"inferred from a generalizable rule -- consistent with (not just assumed from) "
              f"the measurement above.")
        return results

    # ==================================================================
    # EXPLAIN / RESEARCH REPORT
    # ==================================================================

    def explain(self, sentence):
        """
        A single research report for one prediction: the prediction
        itself, its confidence, attention focus, the strongest embedding
        dimension, the strongest firing neuron, the dominant output
        dimension, and the top contributing weights/neurons/embedding
        dimensions from contribution_analysis().
        """
        words, ids, cache = self._forward(sentence)
        i = len(ids) - 1
        predicted_id = self._predicted_id_at(cache, i)
        predicted_token = self.tokenizer.id_to_token[predicted_id]
        confidence = cache["probs"][i][predicted_id]

        print(f"\n===== EXPLAIN: '{sentence}' =====")
        print(f"\nPrediction\n  {predicted_token}")

        top_attn_j = max(range(i + 1), key=lambda j: cache["attn_weights"][i][j])
        print(f"\nReason")
        print(f"  Attention focused {cache['attn_weights'][i][top_attn_j] * 100:.0f}% on "
              f"'{words[top_attn_j]}' (position {top_attn_j})")
        e_i = cache["e"][i]
        top_dim = max(range(D_MODEL), key=lambda d: abs(e_i[d]))
        print(f"  Embedding dimension {top_dim} strongly activated ({e_i[top_dim]:+.3f})")
        h_i = cache["h"][i]
        top_neuron = max(range(D_FF), key=lambda k: h_i[k])
        print(f"  Neuron {top_neuron} fired strongest ({h_i[top_neuron]:.3f})")
        ln2_i = cache["ln2"][i]
        top_out_dim = max(range(D_MODEL), key=lambda d: abs(self.model.Wout[predicted_id][d] * ln2_i[d]))
        print(f"  Output (ln2) dimension {top_out_dim} dominated the logit "
              f"(contribution={self.model.Wout[predicted_id][top_out_dim] * ln2_i[top_out_dim]:+.3f})")

        analysis = self.contribution_analysis(sentence, top_k=10)

        print(f"\nConfidence\n  {confidence * 100:.1f}%")
        return {"prediction": predicted_token, "confidence": confidence, "analysis": analysis}

    def generate_report(self, sentence, expected_token=None):
        """
        The full research report: forward pass trace, attention, activation
        profile, gradient statistics, contribution analysis, knowledge
        localization (if `expected_token` given), weight importance, and
        embedding analysis for the tokens in `sentence`. Composes the
        other console methods rather than reimplementing them.
        """
        print("\n" + "#" * 78)
        print(f"# RESEARCH REPORT: '{sentence}'")
        print("#" * 78)

        self.trace(sentence)
        self.attention_matrix(sentence)
        self.attention_entropy(sentence)
        self.activation_profile(sentence)
        self.gradient_statistics()
        self.contribution_analysis(sentence)
        if expected_token:
            self.knowledge_localization_report(sentence, expected_token)
        self.weight_importance(sentence, sample_size=40)

        print("\n--- Embedding analysis for tokens in this sentence ---")
        for word in sentence.strip().split():
            self.embedding_norm(word)
            self.nearest_embeddings(word, top_k=3)

        words, ids, cache = self._forward(sentence)
        i = len(ids) - 1
        predicted_id = self._predicted_id_at(cache, i)
        print(f"\n--- Prediction confidence ---")
        print(f"  '{sentence}' -> '{self.tokenizer.id_to_token[predicted_id]}' "
              f"(p={cache['probs'][i][predicted_id]:.4f})")
        print("\n" + "#" * 78)

    # ==================================================================
    # RESEARCH CONSOLE REPL
    # ==================================================================
    # Ten top-level commands, as specified: help, weights, embeddings,
    # neurons, attention, prediction, trace, compare, edit, experiment,
    # exit. Each (other than trace/exit) opens a sub-menu of the specific
    # analyses available in that category if you don't already know the
    # sub-action -- every function above is reachable this way.
    # ==================================================================

    HELP_TEXT = """
Available commands:
  help                                   show this text
  weights [action ...]                   weight inspector
  embeddings [action ...]                embedding inspector
  neurons [action ...]                   neuron inspector
  attention [action ...]                 attention inspector
  prediction [action ...]                predict / explain / report / dataset coverage
  trace <sentence>                       full stage-by-stage forward pass trace
  compare <sentence A> | <sentence B>    compare two predictions side by side
  edit [action ...]                      edit a weight / embedding / neuron
  experiment [action ...]                localization / circuits / editing / layer & embedding algebra
  exit                                   quit

Type a bare command (e.g. just "weights") to see its available actions.
"""

    def _print_actions(self, title, actions):
        print(f"\n{title} -- available actions:")
        for usage, desc in actions:
            print(f"  {usage:45s} {desc}")

    def run(self):
        print(self.HELP_TEXT)
        while True:
            try:
                line = input("\nresearch> ").strip()
            except EOFError:
                break
            if not line:
                continue
            parts = line.split()
            cmd, args = parts[0].lower(), parts[1:]

            try:
                if cmd in ("exit", "quit"):
                    break
                elif cmd == "help":
                    print(self.HELP_TEXT)
                elif cmd == "weights":
                    self._repl_weights(args)
                elif cmd == "embeddings":
                    self._repl_embeddings(args)
                elif cmd == "neurons":
                    self._repl_neurons(args)
                elif cmd == "attention":
                    self._repl_attention(args)
                elif cmd == "prediction":
                    self._repl_prediction(args)
                elif cmd == "trace":
                    if args:
                        self.trace(" ".join(args))
                    else:
                        print("usage: trace <sentence>")
                elif cmd == "compare":
                    sentence_pair = " ".join(args).split("|")
                    if len(sentence_pair) != 2:
                        print("usage: compare <sentence A> | <sentence B>")
                    else:
                        self.model.compare_predictions(sentence_pair[0].strip(), sentence_pair[1].strip())
                elif cmd == "edit":
                    self._repl_edit(args)
                elif cmd == "experiment":
                    self._repl_experiment(args)
                else:
                    print(f"Unknown command '{cmd}'. Type 'help' for the command list.")
            except Exception as exc:
                print(f"[error] {exc}")

    # ---- sub-menus --------------------------------------------------

    def _repl_weights(self, args):
        actions = [
            ("weights all [layer]", "show every weight (value/layer/neuron/index/magnitude)"),
            ("weights stats", "overall weight statistics"),
            ("weights largest <n>", "top-n weights by magnitude"),
            ("weights smallest <n>", "bottom-n weights by magnitude"),
            ("weights histogram <layer>", "ASCII histogram"),
            ("weights distribution [layer]", "percentile summary"),
            ("weights layer <layer>", "per-layer statistics"),
            ("weights neuron <layer> <n>", "per-neuron statistics"),
            ("weights search <value> [tol]", "find weights near a value"),
            ("weights connection <layer> <src> <tgt>", "one specific connection"),
        ]
        if not args:
            self._print_actions("weights", actions)
            return
        action, rest = args[0], args[1:]
        if action == "all":
            self.show_all_weights(rest[0] if rest else None)
        elif action == "stats":
            self.show_weight_statistics()
        elif action == "largest":
            self.largest_weights(int(rest[0]) if rest else 10)
        elif action == "smallest":
            self.smallest_weights(int(rest[0]) if rest else 10)
        elif action == "histogram":
            self.weight_histogram(rest[0] if rest else None)
        elif action == "distribution":
            self.weight_distribution(rest[0] if rest else None)
        elif action == "layer":
            self.layer_weight_statistics(rest[0])
        elif action == "neuron":
            self.neuron_weight_statistics(rest[0], int(rest[1]))
        elif action == "search":
            self.search_weight(float(rest[0]), float(rest[1]) if len(rest) > 1 else 0.01)
        elif action == "connection":
            self.show_connection(rest[0], int(rest[1]), int(rest[2]))
        else:
            self._print_actions("weights", actions)

    def _repl_embeddings(self, args):
        actions = [
            ("embeddings all", "show every token embedding"),
            ("embeddings show <token>", "show one token's embedding"),
            ("embeddings norm <token>", "L2 norm"),
            ("embeddings similarity <t1> <t2>", "cosine + euclidean"),
            ("embeddings nearest <token> [k]", "nearest neighbours"),
            ("embeddings stats", "table-wide statistics"),
        ]
        if not args:
            self._print_actions("embeddings", actions)
            return
        action, rest = args[0], args[1:]
        if action == "all":
            self.show_all_embeddings()
        elif action == "show":
            self.show_embedding(rest[0])
        elif action == "norm":
            self.embedding_norm(rest[0])
        elif action == "similarity":
            self.embedding_similarity(rest[0], rest[1])
        elif action == "nearest":
            self.nearest_embeddings(rest[0], int(rest[1]) if len(rest) > 1 else 5)
        elif action == "stats":
            self.embedding_statistics()
        else:
            self._print_actions("embeddings", actions)

    def _repl_neurons(self, args):
        actions = [
            ("neurons show <layer> <n>", "weights, bias, status"),
            ("neurons activation <sentence>", "hidden activations for a sentence"),
            ("neurons average <n>", "average activation across the corpus"),
            ("neurons most <sentence> [k]", "most active neurons"),
            ("neurons least <sentence> [k]", "least active neurons"),
        ]
        if not args:
            self._print_actions("neurons", actions)
            return
        action, rest = args[0], args[1:]
        if action == "show":
            self.show_neuron(rest[0], int(rest[1]))
        elif action == "activation":
            self.neuron_activation(" ".join(rest))
        elif action == "average":
            self.average_activation(int(rest[0]))
        elif action == "most":
            sentence, k = self._split_trailing_int(rest, default_k=5)
            self.most_active_neurons(sentence, k)
        elif action == "least":
            sentence, k = self._split_trailing_int(rest, default_k=5)
            self.least_active_neurons(sentence, k)
        else:
            self._print_actions("neurons", actions)

    @staticmethod
    def _split_trailing_int(tokens, default_k):
        """Splits `tokens` into (sentence, k): if the last token is an integer, it's k; otherwise default_k."""
        if tokens and tokens[-1].lstrip("-").isdigit():
            return " ".join(tokens[:-1]), int(tokens[-1])
        return " ".join(tokens), default_k

    def _repl_attention(self, args):
        actions = [
            ("attention matrix <sentence>", "raw attention matrix"),
            ("attention heatmap <sentence>", "ASCII heatmap"),
            ("attention entropy <sentence>", "per-position entropy"),
            ("attention average", "corpus-averaged attention matrix"),
            ("attention highest [k]", "highest average attention pairs"),
            ("attention lowest [k]", "lowest average attention pairs"),
            ("attention disable <sentence>", "ablate the (only) attention head"),
        ]
        if not args:
            self._print_actions("attention", actions)
            return
        action, rest = args[0], args[1:]
        if action == "matrix":
            self.attention_matrix(" ".join(rest))
        elif action == "heatmap":
            self.attention_heatmap_ascii(" ".join(rest))
        elif action == "entropy":
            self.attention_entropy(" ".join(rest))
        elif action == "average":
            self.average_attention()
        elif action == "highest":
            self.highest_attention_pairs(int(rest[0]) if rest else 5)
        elif action == "lowest":
            self.lowest_attention_pairs(int(rest[0]) if rest else 5)
        elif action == "disable":
            self.disable_attention_head(" ".join(rest))
        else:
            self._print_actions("attention", actions)

    def _repl_prediction(self, args):
        actions = [
            ("prediction predict <sentence>", "run inference"),
            ("prediction explain <sentence>", "explain one prediction"),
            ("prediction report <sentence> [expected]", "full research report"),
            ("prediction coverage", "dataset coverage + generalization test"),
        ]
        if not args:
            self._print_actions("prediction", actions)
            return
        action, rest = args[0], args[1:]
        if action == "predict":
            print(self.model.predict(" ".join(rest)))
        elif action == "explain":
            self.explain(" ".join(rest))
        elif action == "report":
            expected = rest[-1] if len(rest) > 2 else None
            sentence = " ".join(rest[:-1] if expected else rest)
            self.generate_report(sentence, expected)
        elif action == "coverage":
            self.dataset_coverage_report()
        else:
            self._print_actions("prediction", actions)

    def _repl_edit(self, args):
        actions = [
            ("edit weight <layer> <row> <col> <value>", "set one weight"),
            ("edit embedding <token> <dim> <value>", "set one embedding dimension"),
            ("edit restore_embedding <token>", "undo an embedding edit"),
            ("edit disable_neuron <layer> <n>", "silence a neuron (reversible)"),
            ("edit enable_neuron <layer> <n>", "un-silence a neuron"),
            ("edit zero_neuron <layer> <n>", "zero a neuron's weights"),
            ("edit randomize_neuron <layer> <n>", "randomize a neuron's weights"),
            ("edit restore_neuron <layer> <n>", "undo zero/randomize_neuron"),
        ]
        if not args:
            self._print_actions("edit", actions)
            return
        action, rest = args[0], args[1:]
        if action == "weight":
            self.change_single_weight(rest[0], int(rest[1]), int(rest[2]), float(rest[3]))
        elif action == "embedding":
            self.edit_embedding(rest[0], int(rest[1]), float(rest[2]))
        elif action == "restore_embedding":
            self.restore_embedding(rest[0])
        elif action == "disable_neuron":
            self.disable_neuron(rest[0], int(rest[1]))
        elif action == "enable_neuron":
            self.enable_neuron(rest[0], int(rest[1]))
        elif action == "zero_neuron":
            self.zero_neuron(rest[0], int(rest[1]))
        elif action == "randomize_neuron":
            self.randomize_neuron(rest[0], int(rest[1]))
        elif action == "restore_neuron":
            self.restore_neuron(rest[0], int(rest[1]))
        else:
            self._print_actions("edit", actions)

    def change_single_weight(self, layer, row, col, value):
        """Console-level pass-through to the model's own change_single_weight (kept for the REPL's 'edit' command)."""
        self.model.change_single_weight(layer, row, col, value)

    def _repl_experiment(self, args):
        actions = [
            ("experiment localize <sentence> <expected_token>", "knowledge localization"),
            ("experiment circuit <sentence>", "circuit discovery"),
            ("experiment replace_fact <subject> <old> <new>", "edit a fact without retraining"),
            ("experiment restore_output", "undo replace_fact"),
            ("experiment contribution <sentence>", "contribution analysis"),
            ("experiment importance <sentence> [layer]", "weight importance (perturbation)"),
            ("experiment zero_layer <layer>", "zero a whole layer"),
            ("experiment noise_layer <layer> <std>", "add noise to a layer"),
            ("experiment scale_layer <layer> <factor>", "scale a layer"),
            ("experiment duplicate_layer <source> <target>", "copy one layer onto another"),
            ("experiment restore_layer <layer>", "undo a layer experiment"),
            ("experiment swap_embeddings <t1> <t2>", "swap two embeddings"),
            ("experiment average_embeddings <t1> <t2>", "average two embeddings"),
            ("experiment rotate_embeddings <dimA> <dimB> <deg>", "rotate the embedding space"),
            ("experiment gradients", "gradient statistics/largest/smallest/norm/heatmap"),
        ]
        if not args:
            self._print_actions("experiment", actions)
            return
        action, rest = args[0], args[1:]
        if action == "localize":
            self.knowledge_localization_report(" ".join(rest[:-1]), rest[-1])
        elif action == "circuit":
            self.circuit_discovery(" ".join(rest))
        elif action == "replace_fact":
            self.replace_fact(rest[0], rest[1], rest[2])
        elif action == "restore_output":
            self.restore_output_layer()
        elif action == "contribution":
            self.contribution_analysis(" ".join(rest))
        elif action == "importance":
            layer = rest[-1] if len(rest) > 1 and rest[-1] in self._weight_registry() else None
            sentence = " ".join(rest[:-1] if layer else rest)
            self.weight_importance(sentence, layer=layer)
        elif action == "zero_layer":
            self.zero_layer(rest[0])
        elif action == "noise_layer":
            self.noise_layer(rest[0], float(rest[1]))
        elif action == "scale_layer":
            self.scale_layer(rest[0], float(rest[1]))
        elif action == "duplicate_layer":
            self.duplicate_layer(rest[0], rest[1])
        elif action == "restore_layer":
            self.restore_layer(rest[0])
        elif action == "swap_embeddings":
            self.swap_embeddings(rest[0], rest[1])
        elif action == "average_embeddings":
            self.average_embeddings(rest[0], rest[1])
        elif action == "rotate_embeddings":
            self.rotate_embedding_space(int(rest[0]), int(rest[1]), float(rest[2]))
        elif action == "gradients":
            self.gradient_statistics()
            self.largest_gradients()
            self.smallest_gradients()
            self.gradient_norm()
            self.gradient_heatmap_ascii()
        else:
            self._print_actions("experiment", actions)


# ==============================================================================
# MAIN
# ==============================================================================

if __name__ == "__main__":
    print("=" * 78)
    print("GENESIS RESEARCH CONSOLE")
    print("Building on genesis_micro_lm.py (unmodified) as a mechanistic-")
    print("interpretability research platform.")
    print("=" * 78)

    console = ResearchConsole.bootstrap(epochs=400, lr=0.15, print_every=100)
    console.run()
