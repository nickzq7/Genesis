"""
================================================================================
GENESIS MICRO LM
A fully trainable, fully inspectable micro language model built from
first principles in pure Python.

--------------------------------------------------------------------------------
WHY THIS EXISTS
--------------------------------------------------------------------------------
This file is NOT about performance and NOT about using machine learning
libraries. There is no PyTorch, no NumPy, no autodiff. Every number that
moves through this model moves because a line of Python code you can read
put it there.

The goal is understanding: every embedding, every attention weight, every
gradient, every parameter update is implemented explicitly, so that a human
can pause execution and inspect (or hand-edit) any part of the computation.

--------------------------------------------------------------------------------
PIPELINE
--------------------------------------------------------------------------------
    Dataset
      -> Tokenizer -> Vocabulary -> Token IDs
      -> Token Embedding (trainable)
      -> Positional Embedding (trainable)
      -> Single-Head Causal Self-Attention (Query / Key / Value)
      -> Residual connection -> Layer Normalization
      -> Feed-Forward Network (Linear -> ReLU -> Linear)
      -> Residual connection -> Layer Normalization
      -> Output projection -> Softmax
      -> Cross-Entropy Loss
      -> Manual Backpropagation (no autodiff)
      -> Gradient Descent parameter update

--------------------------------------------------------------------------------
A NOTE ON THE ARCHITECTURE
--------------------------------------------------------------------------------
A full multi-head, multi-layer Transformer with hand-derived backpropagation
is possible to write, but for a *single educational file* it becomes a maze
of index bookkeeping that actively works against the goal of this project
(clarity and inspectability). Correctness matters more than architectural
sophistication here, so this file implements the smallest architecture that
is still an honest Transformer:

    - one attention head
    - one Transformer block (Q/K/V attention + residual + LayerNorm,
      followed by a feed-forward network + residual + LayerNorm)
    - causal (autoregressive) masking, so the model is a real next-token
      predictor, not a lookup table

Every step of forward and backward computation for this block is derived
and implemented by hand below (see the comments in `GenesisMicroLM.forward`
and `GenesisMicroLM.backward`).
================================================================================
"""

import math
import random
import pickle

# --------------------------------------------------------------------------
# Reproducibility: fixed seed so training behaves the same way every run.
# --------------------------------------------------------------------------
random.seed(42)

# --------------------------------------------------------------------------
# GLOBAL DEBUG SWITCH
# --------------------------------------------------------------------------
# When True, every forward pass prints every intermediate stage: tokens,
# embeddings, positional embeddings, queries, keys, values, the attention
# matrix, feed-forward activations, final scores and the prediction.
#
# NOTE: forward() is called once per training example per epoch, so leaving
# DEBUG on during train() will print a very large amount of output. Turn it
# on for a single trace_prediction()/predict() call if you just want to
# watch one sentence flow through the network.
# --------------------------------------------------------------------------
DEBUG = False

# --------------------------------------------------------------------------
# MODEL HYPERPARAMETERS
# --------------------------------------------------------------------------
D_MODEL = 12        # embedding / hidden dimension
D_FF = 24            # feed-forward hidden dimension
MAX_SEQ_LEN = 10     # maximum sequence length the positional table supports
LN_EPS = 1e-5        # layer norm epsilon


# ==============================================================================
# SECTION 1 : LOW-LEVEL MATH PRIMITIVES
# ==============================================================================
# Everything below operates on plain Python lists (vectors) and lists-of-lists
# (matrices). There is no tensor library underneath any of this -- these are
# the "kernels" that every other part of the model is built out of.
# ==============================================================================

def zeros_vector(n):
    """A length-n vector of zeros."""
    return [0.0 for _ in range(n)]


def zeros_matrix(rows, cols):
    """A rows x cols matrix of zeros."""
    return [[0.0 for _ in range(cols)] for _ in range(rows)]


def random_vector(n):
    """A length-n vector, randomly initialised (LeCun-style uniform init)."""
    limit = 1.0 / math.sqrt(n)
    return [random.uniform(-limit, limit) for _ in range(n)]


def random_matrix(rows, cols):
    """A rows x cols matrix, randomly initialised (Xavier/LeCun-style)."""
    limit = 1.0 / math.sqrt(cols)
    return [[random.uniform(-limit, limit) for _ in range(cols)] for _ in range(rows)]


def vec_add(a, b):
    """Elementwise vector addition. Returns a new vector."""
    return [x + y for x, y in zip(a, b)]


def vec_sub(a, b):
    """Elementwise vector subtraction. Returns a new vector."""
    return [x - y for x, y in zip(a, b)]


def vec_scale(a, s):
    """Multiply every element of vector a by scalar s. Returns a new vector."""
    return [x * s for x in a]


def dot(a, b):
    """Dot product of two equal-length vectors."""
    return sum(x * y for x, y in zip(a, b))


def outer(a, b):
    """
    Outer product of vector a (length m) and vector b (length n).
    Returns an m x n matrix. Used to compute weight gradients:
    for a linear layer y = W @ x, dW = outer(dy, x).
    """
    return [[ai * bj for bj in b] for ai in a]


def mat_vec(W, x):
    """Matrix-vector product: W (rows x cols) @ x (cols,) -> (rows,)."""
    return [dot(row, x) for row in W]


def mat_T_vec(W, x):
    """
    Computes W^T @ x without ever materialising the transpose of W.
    W: (rows x cols), x: (rows,) -> result: (cols,)
    Used during backpropagation to push a gradient "backwards" through
    a linear layer: d_input = W^T @ d_output.
    """
    cols = len(W[0])
    result = zeros_vector(cols)
    for i, row in enumerate(W):
        xi = x[i]
        if xi == 0.0:
            continue
        for j, wij in enumerate(row):
            result[j] += wij * xi
    return result


def mat_accum(A, B):
    """In-place accumulation: A += B, elementwise. A and B are same-shape matrices."""
    for i in range(len(A)):
        row_a = A[i]
        row_b = B[i]
        for j in range(len(row_a)):
            row_a[j] += row_b[j]


def vec_accum(a, b):
    """In-place accumulation: a += b, elementwise."""
    for i in range(len(a)):
        a[i] += b[i]


def mat_update(W, dW, lr):
    """In-place gradient descent step: W -= lr * dW."""
    for i in range(len(W)):
        row_w = W[i]
        row_d = dW[i]
        for j in range(len(row_w)):
            row_w[j] -= lr * row_d[j]


def vec_update(v, dv, lr):
    """In-place gradient descent step: v -= lr * dv."""
    for i in range(len(v)):
        v[i] -= lr * dv[i]


def softmax(logits):
    """
    Numerically-stable softmax. Subtracting the max before exponentiating
    prevents overflow and also makes masked (-1e9) entries collapse cleanly
    to a probability of 0.0 instead of producing NaNs.
    """
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def relu(x):
    """Elementwise ReLU: max(0, x)."""
    return [v if v > 0.0 else 0.0 for v in x]


def relu_grad_mask(pre_activation):
    """Elementwise derivative of ReLU, evaluated at the pre-activation values."""
    return [1.0 if v > 0.0 else 0.0 for v in pre_activation]


def layer_norm_forward(x, gamma, beta, eps=LN_EPS):
    """
    Manual Layer Normalization.

    Normalizes x (a single vector) to zero mean / unit variance across its
    own dimensions, then applies a learned elementwise scale (gamma) and
    shift (beta).

        mu    = mean(x)
        var   = mean((x - mu)^2)
        xhat  = (x - mu) / sqrt(var + eps)
        y     = gamma * xhat + beta

    Returns (y, cache) where cache holds everything backward() needs.
    """
    n = len(x)
    mu = sum(x) / n
    var = sum((xi - mu) ** 2 for xi in x) / n
    std = math.sqrt(var + eps)
    xhat = [(xi - mu) / std for xi in x]
    y = [gamma[i] * xhat[i] + beta[i] for i in range(n)]
    cache = (xhat, std)
    return y, cache


def layer_norm_backward(dy, gamma, cache):
    """
    Manual backward pass for Layer Normalization.

    Given the upstream gradient dy = dLoss/dy, returns:
        dx     = dLoss/dx      (to keep propagating backward)
        dgamma = dLoss/dgamma
        dbeta  = dLoss/dbeta

    This is the standard closed-form LayerNorm gradient (the one used in
    every from-scratch deep learning course), derived from differentiating
    xhat = (x - mean(x)) / std through the mean and variance terms.
    """
    xhat, std = cache
    n = len(dy)
    dgamma = [dy[i] * xhat[i] for i in range(n)]
    dbeta = list(dy)
    dxhat = [dy[i] * gamma[i] for i in range(n)]
    sum_dxhat = sum(dxhat)
    sum_dxhat_xhat = sum(dxhat[i] * xhat[i] for i in range(n))
    dx = [
        (dxhat[i] - sum_dxhat / n - xhat[i] * sum_dxhat_xhat / n) / std
        for i in range(n)
    ]
    return dx, dgamma, dbeta


def cross_entropy_and_grad(logits, target_id):
    """
    Combined softmax + cross-entropy loss and gradient.

    loss    = -log(softmax(logits)[target_id])
    dlogits = softmax(logits) - one_hot(target_id)

    (This is the classic simplification: the gradient of softmax+CE with
    respect to the raw logits is just "predicted probabilities minus the
    one-hot target".)
    """
    probs = softmax(logits)
    loss = -math.log(max(probs[target_id], 1e-12))
    dlogits = list(probs)
    dlogits[target_id] -= 1.0
    return loss, probs, dlogits


# ==============================================================================
# SECTION 2 : TOKENIZER / VOCABULARY
# ==============================================================================

class Tokenizer:
    """
    A minimal whitespace tokenizer.

    build_vocabulary() scans the raw corpus lines and assigns every unique
    whitespace-separated token (plus a special end-of-sequence token) an
    integer id, in sorted order so that runs are reproducible.
    """

    EOS_TOKEN = "<EOS>"

    def __init__(self):
        self.token_to_id = {}
        self.id_to_token = {}

    def build_vocabulary(self, corpus_lines):
        """Scans corpus_lines (list of raw strings) and builds the vocabulary."""
        unique_tokens = set()
        for line in corpus_lines:
            for tok in line.strip().split():
                unique_tokens.add(tok)
        unique_tokens.add(self.EOS_TOKEN)

        self.token_to_id = {}
        self.id_to_token = {}
        for idx, tok in enumerate(sorted(unique_tokens)):
            self.token_to_id[tok] = idx
            self.id_to_token[idx] = tok

    def encode(self, tokens):
        """List of token strings -> list of integer ids."""
        return [self.token_to_id[t] for t in tokens]

    def decode(self, ids):
        """List of integer ids -> list of token strings."""
        return [self.id_to_token[i] for i in ids]

    @property
    def vocab_size(self):
        return len(self.token_to_id)


# ==============================================================================
# SECTION 3 : THE MODEL
# ==============================================================================

class GenesisMicroLM:
    """
    A single-head, single-block, causally-masked Transformer language model,
    with every parameter, every forward computation and every gradient
    implemented by hand.

    Parameters (all trainable, all plain Python lists/lists-of-lists):
        token_embedding        : vocab_size x D_MODEL
        positional_embedding   : MAX_SEQ_LEN x D_MODEL
        Wq, Wk, Wv, bq, bk, bv  : attention projections (D_MODEL x D_MODEL, D_MODEL)
        gamma1, beta1           : LayerNorm after attention (D_MODEL, D_MODEL)
        W1, b1                  : feed-forward layer 1 (D_FF x D_MODEL, D_FF)
        W2, b2                  : feed-forward layer 2 (D_MODEL x D_FF, D_MODEL)
        gamma2, beta2           : LayerNorm after feed-forward (D_MODEL, D_MODEL)
        Wout, bout               : output projection (vocab_size x D_MODEL, vocab_size)
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.vocab_size = tokenizer.vocab_size
        self.max_seq_len = MAX_SEQ_LEN

        # ---- Embeddings ----
        self.token_embedding = [random_vector(D_MODEL) for _ in range(self.vocab_size)]
        self.positional_embedding = [random_vector(D_MODEL) for _ in range(self.max_seq_len)]

        # ---- Self-Attention projections ----
        self.Wq = random_matrix(D_MODEL, D_MODEL)
        self.bq = zeros_vector(D_MODEL)
        self.Wk = random_matrix(D_MODEL, D_MODEL)
        self.bk = zeros_vector(D_MODEL)
        self.Wv = random_matrix(D_MODEL, D_MODEL)
        self.bv = zeros_vector(D_MODEL)

        # ---- LayerNorm #1 (post-attention) ----
        self.gamma1 = [1.0] * D_MODEL
        self.beta1 = zeros_vector(D_MODEL)

        # ---- Feed-Forward Network ----
        self.W1 = random_matrix(D_FF, D_MODEL)
        self.b1 = zeros_vector(D_FF)
        self.W2 = random_matrix(D_MODEL, D_FF)
        self.b2 = zeros_vector(D_MODEL)

        # ---- LayerNorm #2 (post-feed-forward) ----
        self.gamma2 = [1.0] * D_MODEL
        self.beta2 = zeros_vector(D_MODEL)

        # ---- Output projection ----
        self.Wout = random_matrix(self.vocab_size, D_MODEL)
        self.bout = zeros_vector(self.vocab_size)

        # ---- Research-utility state ----
        self.disabled_neurons = {}   # layer_name -> set(neuron indices), forced to 0 in forward()
        self._layer_backups = {}     # layer_name -> saved copy, used by zero_layer()/restore_layer()

    # --------------------------------------------------------------------
    # Parameter / gradient registries (used by the inspector + research
    # utilities so they can address any weight matrix or bias by name).
    # --------------------------------------------------------------------

    def _weight_registry(self):
        """Every trainable 2D weight matrix, addressable by name."""
        return {
            "Wq": self.Wq, "Wk": self.Wk, "Wv": self.Wv,
            "W1": self.W1, "W2": self.W2, "Wout": self.Wout,
        }

    def _bias_registry(self):
        """Every trainable 1D bias / LayerNorm vector, addressable by name."""
        return {
            "bq": self.bq, "bk": self.bk, "bv": self.bv,
            "gamma1": self.gamma1, "beta1": self.beta1,
            "b1": self.b1, "b2": self.b2,
            "gamma2": self.gamma2, "beta2": self.beta2,
            "bout": self.bout,
        }

    def _zero_grads(self):
        """A gradient container matching every parameter's shape, all zeros."""
        return {
            "Wq": zeros_matrix(D_MODEL, D_MODEL), "bq": zeros_vector(D_MODEL),
            "Wk": zeros_matrix(D_MODEL, D_MODEL), "bk": zeros_vector(D_MODEL),
            "Wv": zeros_matrix(D_MODEL, D_MODEL), "bv": zeros_vector(D_MODEL),
            "gamma1": zeros_vector(D_MODEL), "beta1": zeros_vector(D_MODEL),
            "W1": zeros_matrix(D_FF, D_MODEL), "b1": zeros_vector(D_FF),
            "W2": zeros_matrix(D_MODEL, D_FF), "b2": zeros_vector(D_MODEL),
            "gamma2": zeros_vector(D_MODEL), "beta2": zeros_vector(D_MODEL),
            "Wout": zeros_matrix(self.vocab_size, D_MODEL), "bout": zeros_vector(self.vocab_size),
            "token_embedding": [zeros_vector(D_MODEL) for _ in range(self.vocab_size)],
            "positional_embedding": [zeros_vector(D_MODEL) for _ in range(self.max_seq_len)],
        }

    # --------------------------------------------------------------------
    # FORWARD PASS
    # --------------------------------------------------------------------

    def forward(self, token_ids):
        """
        Runs one sequence of token ids through the full pipeline:

            embedding -> causal self-attention -> residual+LN
                      -> feed-forward -> residual+LN -> output -> softmax

        Every intermediate value is written into `cache`, a plain dict, so
        that (a) backward() can use it and (b) the inspector functions can
        show it. Position i's attention is only allowed to look at
        positions 0..i (causal masking) -- this is what makes the model an
        autoregressive next-token predictor rather than a bag-of-words model.

        Returns `cache`.
        """
        n = len(token_ids)
        if n > self.max_seq_len:
            raise ValueError(f"Sequence length {n} exceeds MAX_SEQ_LEN={self.max_seq_len}")

        cache = {
            "token_ids": list(token_ids),
            "e": [], "q": [], "k": [], "v": [],
            "scores": [], "attn_weights": [], "attn_out": [],
            "r1": [], "ln1": [], "ln1_cache": [],
            "z1": [], "h": [], "ff": [],
            "r2": [], "ln2": [], "ln2_cache": [],
            "logits": [], "probs": [],
        }

        if DEBUG:
            words = self.tokenizer.decode(token_ids)
            print("\n" + "=" * 70)
            print(f"[DEBUG] FORWARD PASS  |  tokens = {words}  |  ids = {token_ids}")
            print("=" * 70)

        # ---- Stage 1: token embedding + positional embedding ----
        for i, tid in enumerate(token_ids):
            e_i = vec_add(self.token_embedding[tid], self.positional_embedding[i])
            cache["e"].append(e_i)
        if DEBUG:
            print("[DEBUG] Stage 1 - Embeddings (token + positional):")
            for i, e_i in enumerate(cache["e"]):
                print(f"         pos {i} ({self.tokenizer.id_to_token[token_ids[i]]:>10s}): "
                      f"{[round(v, 3) for v in e_i]}")

        # ---- Stage 2: Query / Key / Value projections ----
        for i in range(n):
            q_i = vec_add(mat_vec(self.Wq, cache["e"][i]), self.bq)
            k_i = vec_add(mat_vec(self.Wk, cache["e"][i]), self.bk)
            v_i = vec_add(mat_vec(self.Wv, cache["e"][i]), self.bv)
            cache["q"].append(q_i)
            cache["k"].append(k_i)
            cache["v"].append(v_i)
        if DEBUG:
            print("[DEBUG] Stage 2 - Queries / Keys / Values:")
            for i in range(n):
                print(f"         pos {i}: Q={[round(x, 3) for x in cache['q'][i]]}")
                print(f"                K={[round(x, 3) for x in cache['k'][i]]}")
                print(f"                V={[round(x, 3) for x in cache['v'][i]]}")

        # ---- Stage 3: causal scaled dot-product self-attention ----
        scale = 1.0 / math.sqrt(D_MODEL)
        NEG_INF = -1.0e9
        for i in range(n):
            raw_scores = []
            for j in range(n):
                if j <= i:
                    raw_scores.append(dot(cache["q"][i], cache["k"][j]) * scale)
                else:
                    raw_scores.append(NEG_INF)  # causal mask: cannot see the future
            weights_i = softmax(raw_scores)

            attn_out_i = zeros_vector(D_MODEL)
            for j in range(n):
                if weights_i[j] != 0.0:
                    attn_out_i = vec_add(attn_out_i, vec_scale(cache["v"][j], weights_i[j]))

            cache["scores"].append(raw_scores)
            cache["attn_weights"].append(weights_i)
            cache["attn_out"].append(attn_out_i)
        if DEBUG:
            print("[DEBUG] Stage 3 - Causal Attention Matrix (rows=query pos, cols=key pos):")
            for i in range(n):
                print(f"         {[round(w, 3) for w in cache['attn_weights'][i]]}")

        # ---- Stage 4: residual connection + LayerNorm #1 ----
        for i in range(n):
            r1_i = vec_add(cache["e"][i], cache["attn_out"][i])
            ln1_i, ln1_cache_i = layer_norm_forward(r1_i, self.gamma1, self.beta1)
            cache["r1"].append(r1_i)
            cache["ln1"].append(ln1_i)
            cache["ln1_cache"].append(ln1_cache_i)

        # ---- Stage 5: feed-forward network (Linear -> ReLU -> Linear) ----
        for i in range(n):
            z1_i = vec_add(mat_vec(self.W1, cache["ln1"][i]), self.b1)
            h_i = relu(z1_i)
            for idx in self.disabled_neurons.get("ffn", ()):
                if 0 <= idx < len(h_i):
                    h_i[idx] = 0.0  # research utility: forcibly silence a hidden neuron
            ff_i = vec_add(mat_vec(self.W2, h_i), self.b2)
            cache["z1"].append(z1_i)
            cache["h"].append(h_i)
            cache["ff"].append(ff_i)
        if DEBUG:
            print("[DEBUG] Stage 5 - Feed-Forward hidden activations:")
            for i in range(n):
                print(f"         pos {i}: {[round(x, 3) for x in cache['h'][i]]}")

        # ---- Stage 6: residual connection + LayerNorm #2 ----
        for i in range(n):
            r2_i = vec_add(cache["ln1"][i], cache["ff"][i])
            ln2_i, ln2_cache_i = layer_norm_forward(r2_i, self.gamma2, self.beta2)
            cache["r2"].append(r2_i)
            cache["ln2"].append(ln2_i)
            cache["ln2_cache"].append(ln2_cache_i)

        # ---- Stage 7: output projection + softmax ----
        for i in range(n):
            logits_i = vec_add(mat_vec(self.Wout, cache["ln2"][i]), self.bout)
            probs_i = softmax(logits_i)
            cache["logits"].append(logits_i)
            cache["probs"].append(probs_i)
        if DEBUG:
            print("[DEBUG] Stage 7 - Final scores / predictions per position:")
            for i in range(n):
                best_id = max(range(self.vocab_size), key=lambda k: cache["probs"][i][k])
                print(f"         pos {i}: predicted next token = "
                      f"'{self.tokenizer.id_to_token[best_id]}' "
                      f"(p={cache['probs'][i][best_id]:.3f})")
            print("=" * 70)

        return cache

    # --------------------------------------------------------------------
    # BACKWARD PASS  (manual backpropagation -- no autodiff)
    # --------------------------------------------------------------------

    def backward(self, cache, targets):
        """
        Computes gradients of the average cross-entropy loss with respect to
        every trainable parameter, given the forward `cache` and the target
        token ids.

        targets[i] is the token that *should* have been predicted from
        position i (i.e. token_ids[i+1]). len(targets) == n - 1: the very
        last position (the end-of-sequence token) has nothing after it, so
        it contributes no loss.

        The derivation, stage by stage (mirroring forward(), in reverse):

          7. softmax + cross-entropy   -> dlogits = probs - one_hot(target)
          7. output projection         -> dWout, dbout, d(ln2)
          6. LayerNorm #2               -> dgamma2, dbeta2, d(r2)
          6. residual split             -> d(ln1) [branch A], d(ff)
          5. feed-forward (linear2)     -> dW2, db2, d(h)
          5. ReLU                       -> d(z1) = d(h) * [z1 > 0]
          5. feed-forward (linear1)     -> dW1, db1, d(ln1) [branch B]
          4. LayerNorm #1               -> dgamma1, dbeta1, d(r1)
          4. residual split             -> d(e) [branch A], d(attn_out)
          3. weighted sum over V         -> d(v_j) accumulated, d(weights)
          3. softmax (attention)        -> d(scores)
          3. scaled dot product         -> d(q_i) accumulated, d(k_j) accumulated
          2. Q/K/V projections          -> dWq/dWk/dWv, dbq/dbk/dbv, d(e) [branches B/C/D]
          1. embedding lookup            -> d(token_embedding), d(positional_embedding)

        Because K and V at position j are read by every query position
        i >= j (causal attention), their gradients must be accumulated
        across all such i before the K/V projection backward pass runs.
        The same is true for the embedding e_i, which feeds into the
        residual path AND the Q, K and V projections.
        """
        n = len(cache["token_ids"])
        num_targets = len(targets)
        grads = self._zero_grads()

        total_loss = 0.0
        correct = 0

        # Per-position accumulators for gradients that flow in from more
        # than one downstream consumer.
        d_ln1_total = [zeros_vector(D_MODEL) for _ in range(n)]
        d_e_total = [zeros_vector(D_MODEL) for _ in range(n)]
        d_k_total = [zeros_vector(D_MODEL) for _ in range(n)]
        d_v_total = [zeros_vector(D_MODEL) for _ in range(n)]

        # ================================================================
        # STAGE 7 + 6 + 5 : output layer, LayerNorm #2, feed-forward
        # ================================================================
        for i in range(num_targets):
            target_id = targets[i]
            loss_i, probs_i, dlogits_i = cross_entropy_and_grad(cache["logits"][i], target_id)
            total_loss += loss_i
            predicted_id = max(range(len(probs_i)), key=lambda k: probs_i[k])
            if predicted_id == target_id:
                correct += 1

            # ---- output projection: logits = Wout @ ln2 + bout ----
            mat_accum(grads["Wout"], outer(dlogits_i, cache["ln2"][i]))
            vec_accum(grads["bout"], dlogits_i)
            d_ln2_i = mat_T_vec(self.Wout, dlogits_i)

            # ---- LayerNorm #2 ----
            dr2_i, dgamma2_i, dbeta2_i = layer_norm_backward(d_ln2_i, self.gamma2, cache["ln2_cache"][i])
            vec_accum(grads["gamma2"], dgamma2_i)
            vec_accum(grads["beta2"], dbeta2_i)

            # ---- residual split: r2 = ln1 + ff  ->  gradient flows to both ----
            d_ff_i = dr2_i
            vec_accum(d_ln1_total[i], dr2_i)

            # ---- feed-forward layer 2: ff = W2 @ h + b2 ----
            mat_accum(grads["W2"], outer(d_ff_i, cache["h"][i]))
            vec_accum(grads["b2"], d_ff_i)
            dh_i = mat_T_vec(self.W2, d_ff_i)

            # research utility: neurons silenced in forward() get zero gradient
            for idx in self.disabled_neurons.get("ffn", ()):
                if 0 <= idx < len(dh_i):
                    dh_i[idx] = 0.0

            # ---- ReLU ----
            relu_mask = relu_grad_mask(cache["z1"][i])
            dz1_i = [dh_i[k] * relu_mask[k] for k in range(D_FF)]

            # ---- feed-forward layer 1: z1 = W1 @ ln1 + b1 ----
            mat_accum(grads["W1"], outer(dz1_i, cache["ln1"][i]))
            vec_accum(grads["b1"], dz1_i)
            d_ln1_from_ffn = mat_T_vec(self.W1, dz1_i)
            vec_accum(d_ln1_total[i], d_ln1_from_ffn)

        # ================================================================
        # STAGE 4 + 3 + 2 : LayerNorm #1, causal self-attention, Q projection
        # ================================================================
        scale = 1.0 / math.sqrt(D_MODEL)
        for i in range(n):
            # ---- LayerNorm #1 ----
            dr1_i, dgamma1_i, dbeta1_i = layer_norm_backward(d_ln1_total[i], self.gamma1, cache["ln1_cache"][i])
            vec_accum(grads["gamma1"], dgamma1_i)
            vec_accum(grads["beta1"], dbeta1_i)

            # ---- residual split: r1 = e + attn_out  ->  gradient flows to both ----
            vec_accum(d_e_total[i], dr1_i)
            d_attn_out_i = dr1_i

            # ---- weighted sum over V:  attn_out_i = sum_j weights[i][j] * v_j ----
            weights_i = cache["attn_weights"][i]
            d_weights_i = zeros_vector(n)
            for j in range(n):
                if weights_i[j] != 0.0:
                    vec_accum(d_v_total[j], vec_scale(d_attn_out_i, weights_i[j]))
                    d_weights_i[j] = dot(d_attn_out_i, cache["v"][j])

            # ---- softmax backward (attention weights over allowed j <= i) ----
            # Standard softmax Jacobian: dscore_j = w_j * (dw_j - sum_k w_k * dw_k)
            sum_w_dw = sum(weights_i[j] * d_weights_i[j] for j in range(n))
            d_scores_i = zeros_vector(n)
            for j in range(i + 1):  # masked positions (j > i) have weight 0 -> zero gradient
                d_scores_i[j] = weights_i[j] * (d_weights_i[j] - sum_w_dw)

            # ---- scaled dot product: scores[i][j] = dot(q_i, k_j) * scale ----
            d_q_i = zeros_vector(D_MODEL)
            for j in range(i + 1):
                if d_scores_i[j] != 0.0:
                    d_q_i = vec_add(d_q_i, vec_scale(cache["k"][j], d_scores_i[j] * scale))
                    vec_accum(d_k_total[j], vec_scale(cache["q"][i], d_scores_i[j] * scale))

            # ---- Query projection: q_i = Wq @ e_i + bq ----
            mat_accum(grads["Wq"], outer(d_q_i, cache["e"][i]))
            vec_accum(grads["bq"], d_q_i)
            vec_accum(d_e_total[i], mat_T_vec(self.Wq, d_q_i))

        # ================================================================
        # Key / Value projections (gradients fully accumulated above,
        # across every query position that attended to each key/value)
        # ================================================================
        for j in range(n):
            mat_accum(grads["Wk"], outer(d_k_total[j], cache["e"][j]))
            vec_accum(grads["bk"], d_k_total[j])
            vec_accum(d_e_total[j], mat_T_vec(self.Wk, d_k_total[j]))

            mat_accum(grads["Wv"], outer(d_v_total[j], cache["e"][j]))
            vec_accum(grads["bv"], d_v_total[j])
            vec_accum(d_e_total[j], mat_T_vec(self.Wv, d_v_total[j]))

        # ================================================================
        # STAGE 1 : embedding lookup
        # e_i = token_embedding[token_ids[i]] + positional_embedding[i]
        # ================================================================
        for i in range(n):
            tid = cache["token_ids"][i]
            vec_accum(grads["token_embedding"][tid], d_e_total[i])
            vec_accum(grads["positional_embedding"][i], d_e_total[i])

        # The loss reported/optimised is the *average* cross-entropy across
        # the num_targets positions, but every gradient computed above was
        # accumulated as a raw sum over those positions. To make the
        # gradients consistent with the averaged loss (d(avg_loss)/d(theta)
        # = (1/num_targets) * sum_i d(loss_i)/d(theta)), rescale every
        # gradient tensor by 1/num_targets before returning.
        denom = max(num_targets, 1)
        for key, value in grads.items():
            if key in ("token_embedding", "positional_embedding"):
                for vec in value:
                    for idx in range(len(vec)):
                        vec[idx] /= denom
            elif value and isinstance(value[0], list):
                for row in value:
                    for idx in range(len(row)):
                        row[idx] /= denom
            else:
                for idx in range(len(value)):
                    value[idx] /= denom

        avg_loss = total_loss / denom
        accuracy = correct / denom
        return grads, avg_loss, accuracy

    def apply_gradients(self, grads, lr):
        """One step of plain (non-adaptive) gradient descent: theta -= lr * d(theta)."""
        mat_update(self.Wq, grads["Wq"], lr); vec_update(self.bq, grads["bq"], lr)
        mat_update(self.Wk, grads["Wk"], lr); vec_update(self.bk, grads["bk"], lr)
        mat_update(self.Wv, grads["Wv"], lr); vec_update(self.bv, grads["bv"], lr)
        vec_update(self.gamma1, grads["gamma1"], lr); vec_update(self.beta1, grads["beta1"], lr)
        mat_update(self.W1, grads["W1"], lr); vec_update(self.b1, grads["b1"], lr)
        mat_update(self.W2, grads["W2"], lr); vec_update(self.b2, grads["b2"], lr)
        vec_update(self.gamma2, grads["gamma2"], lr); vec_update(self.beta2, grads["beta2"], lr)
        mat_update(self.Wout, grads["Wout"], lr); vec_update(self.bout, grads["bout"], lr)
        for tid in range(self.vocab_size):
            vec_update(self.token_embedding[tid], grads["token_embedding"][tid], lr)
        for pos in range(self.max_seq_len):
            vec_update(self.positional_embedding[pos], grads["positional_embedding"][pos], lr)

    # --------------------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------------------

    def _prepare_training_examples(self, corpus_lines):
        """
        Turns raw corpus lines into (token_ids, targets) pairs.

        Each line becomes one sequence with an end-of-sequence token
        appended, e.g.:

            "India capital New_Delhi"
                -> tokens  = [India, capital, New_Delhi, <EOS>]
                -> ids     = [id(India), id(capital), id(New_Delhi), id(<EOS>)]
                -> targets = ids[1:]   (what should be predicted from each
                                        position: capital, New_Delhi, <EOS>)
        """
        examples = []
        for line in corpus_lines:
            words = line.strip().split() + [self.tokenizer.EOS_TOKEN]
            ids = self.tokenizer.encode(words)
            targets = ids[1:]
            examples.append((ids, targets))
        return examples

    def train(self, corpus_lines, epochs=400, lr=0.15, print_every=25):
        """
        Trains the model with plain stochastic gradient descent: one
        forward + backward + parameter update per training example, one
        epoch = one pass over every example (in shuffled order).

        Prints Epoch / Loss / Accuracy every `print_every` epochs.
        Returns the training history as a list of (epoch, loss, accuracy).
        """
        examples = self._prepare_training_examples(corpus_lines)
        history = []

        print(f"[TRAIN] {len(examples)} examples | {epochs} epochs | lr={lr}")
        for epoch in range(1, epochs + 1):
            random.shuffle(examples)
            epoch_loss = 0.0
            epoch_acc = 0.0
            for token_ids, targets in examples:
                cache = self.forward(token_ids)
                grads, loss, acc = self.backward(cache, targets)
                self.apply_gradients(grads, lr)
                epoch_loss += loss
                epoch_acc += acc
            epoch_loss /= len(examples)
            epoch_acc /= len(examples)
            history.append((epoch, epoch_loss, epoch_acc))
            if epoch == 1 or epoch % print_every == 0 or epoch == epochs:
                print(f"  Epoch {epoch:4d} | Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc * 100:5.1f}%")
        return history

    # --------------------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------------------

    def predict(self, sentence, max_new_tokens=6, verbose=False):
        """
        Autoregressive next-token generation.

        Feeds `sentence` through the model, takes the highest-probability
        next token from the *last* position, appends it, and repeats until
        the model produces <EOS> or `max_new_tokens` new tokens have been
        generated. Returns the generated continuation as a string (the
        <EOS> token itself is not included).
        """
        words = sentence.strip().split()
        ids = list(self.tokenizer.encode(words))
        eos_id = self.tokenizer.token_to_id[self.tokenizer.EOS_TOKEN]
        generated = []

        for _ in range(max_new_tokens):
            if len(ids) >= self.max_seq_len:
                break
            cache = self.forward(ids)
            last_probs = cache["probs"][-1]
            next_id = max(range(len(last_probs)), key=lambda k: last_probs[k])
            if verbose:
                next_tok = self.tokenizer.id_to_token[next_id]
                print(f"    -> next token: '{next_tok}' (p={last_probs[next_id]:.3f})")
            if next_id == eos_id:
                break
            ids.append(next_id)
            generated.append(next_id)

        return " ".join(self.tokenizer.decode(generated))

    # --------------------------------------------------------------------
    # SAVE / LOAD
    # --------------------------------------------------------------------

    def save_model(self, filename):
        """Serialises every parameter and the vocabulary to `filename` with pickle."""
        state = {
            "token_to_id": self.tokenizer.token_to_id,
            "id_to_token": self.tokenizer.id_to_token,
            "token_embedding": self.token_embedding,
            "positional_embedding": self.positional_embedding,
            "Wq": self.Wq, "bq": self.bq,
            "Wk": self.Wk, "bk": self.bk,
            "Wv": self.Wv, "bv": self.bv,
            "gamma1": self.gamma1, "beta1": self.beta1,
            "W1": self.W1, "b1": self.b1,
            "W2": self.W2, "b2": self.b2,
            "gamma2": self.gamma2, "beta2": self.beta2,
            "Wout": self.Wout, "bout": self.bout,
            "d_model": D_MODEL, "d_ff": D_FF, "max_seq_len": self.max_seq_len,
        }
        with open(filename, "wb") as f:
            pickle.dump(state, f)
        print(f"[SAVE] model + vocabulary written to '{filename}'")

    def load_model(self, filename):
        """Restores every parameter and the vocabulary from `filename`."""
        with open(filename, "rb") as f:
            state = pickle.load(f)

        self.tokenizer.token_to_id = state["token_to_id"]
        self.tokenizer.id_to_token = state["id_to_token"]
        self.vocab_size = len(state["token_to_id"])
        self.max_seq_len = state["max_seq_len"]

        self.token_embedding = state["token_embedding"]
        self.positional_embedding = state["positional_embedding"]
        self.Wq, self.bq = state["Wq"], state["bq"]
        self.Wk, self.bk = state["Wk"], state["bk"]
        self.Wv, self.bv = state["Wv"], state["bv"]
        self.gamma1, self.beta1 = state["gamma1"], state["beta1"]
        self.W1, self.b1 = state["W1"], state["b1"]
        self.W2, self.b2 = state["W2"], state["b2"]
        self.gamma2, self.beta2 = state["gamma2"], state["beta2"]
        self.Wout, self.bout = state["Wout"], state["bout"]

        print(f"[LOAD] model + vocabulary restored from '{filename}'")

    # ==================================================================
    # SECTION 4 : INSPECTOR
    # ==================================================================
    # Tools for looking directly at what the model has learned: raw
    # weights, biases, embeddings, and a full trace of how one sentence
    # flows through every stage of the pipeline.
    # ==================================================================

    def print_all_weights(self):
        """Prints every trainable weight matrix in full."""
        for name, W in self._weight_registry().items():
            print(f"\n--- Weight matrix '{name}'  (shape {len(W)} x {len(W[0])}) ---")
            for row in W:
                print("  " + " ".join(f"{v:7.4f}" for v in row))

    def print_all_biases(self):
        """Prints every trainable bias / LayerNorm vector in full."""
        for name, b in self._bias_registry().items():
            print(f"{name:8s} (len {len(b):3d}): " + " ".join(f"{v:7.4f}" for v in b))

    def print_all_embeddings(self):
        """Prints the full token embedding table and positional embedding table."""
        print("--- Token embeddings ---")
        for tid in range(self.vocab_size):
            token = self.tokenizer.id_to_token[tid]
            vec = self.token_embedding[tid]
            print(f"  [{tid:3d}] {token:>12s}: " + " ".join(f"{v:7.4f}" for v in vec))
        print("\n--- Positional embeddings ---")
        for pos in range(self.max_seq_len):
            vec = self.positional_embedding[pos]
            print(f"  pos {pos}: " + " ".join(f"{v:7.4f}" for v in vec))

    def print_token_embedding(self, token):
        """Prints the embedding vector for a single token string."""
        if token not in self.tokenizer.token_to_id:
            print(f"'{token}' is not in the vocabulary.")
            return
        tid = self.tokenizer.token_to_id[token]
        vec = self.token_embedding[tid]
        print(f"embedding['{token}'] (id={tid}): " + " ".join(f"{v:7.4f}" for v in vec))

    def print_neuron_weights(self, layer, neuron):
        """
        Prints the incoming weight row for a single "neuron" (output unit)
        of a named weight matrix, plus its bias if one exists.

        `layer` is a name from _weight_registry(), e.g. 'W1' (feed-forward
        hidden layer), 'Wq', 'Wk', 'Wv', 'W2', or 'Wout'.
        `neuron` is the row index (i.e. which output unit).
        """
        registry = self._weight_registry()
        if layer not in registry:
            print(f"Unknown layer '{layer}'. Known layers: {list(registry.keys())}")
            return
        W = registry[layer]
        if not (0 <= neuron < len(W)):
            print(f"Neuron index {neuron} out of range for layer '{layer}' (0..{len(W) - 1}).")
            return
        bias_name = {"W1": "b1", "W2": "b2", "Wq": "bq", "Wk": "bk", "Wv": "bv", "Wout": "bout"}.get(layer)
        bias_val = self._bias_registry()[bias_name][neuron] if bias_name else None
        print(f"{layer}[{neuron}] weights: " + " ".join(f"{v:7.4f}" for v in W[neuron]))
        if bias_val is not None:
            print(f"{layer}[{neuron}] bias   : {bias_val:.4f}")

    def _run_and_trace(self, sentence):
        """Shared helper: tokenizes (with EOS appended) and runs forward()."""
        words = sentence.strip().split()
        ids = self.tokenizer.encode(words)
        cache = self.forward(ids)
        return words, ids, cache

    def trace_prediction(self, sentence):
        """
        Runs `sentence` through the model and prints every intermediate
        stage in full detail: tokens, ids, embeddings, Q/K/V, attention
        weights, feed-forward activations, output scores, and the final
        prediction at the last position.
        """
        words, ids, cache = self._run_and_trace(sentence)
        n = len(ids)
        print(f"\n===== TRACE: '{sentence}' =====")
        print(f"Tokens   : {words}")
        print(f"Token IDs: {ids}")
        for i in range(n):
            print(f"\n-- position {i} ('{words[i]}') --")
            print(f"  embedding      : {[round(v, 4) for v in cache['e'][i]]}")
            print(f"  query          : {[round(v, 4) for v in cache['q'][i]]}")
            print(f"  key            : {[round(v, 4) for v in cache['k'][i]]}")
            print(f"  value          : {[round(v, 4) for v in cache['v'][i]]}")
            print(f"  attn weights   : {[round(v, 4) for v in cache['attn_weights'][i]]}")
            print(f"  attn output    : {[round(v, 4) for v in cache['attn_out'][i]]}")
            print(f"  ln1 (post-attn): {[round(v, 4) for v in cache['ln1'][i]]}")
            print(f"  ff hidden      : {[round(v, 4) for v in cache['h'][i]]}")
            print(f"  ln2 (post-ff)  : {[round(v, 4) for v in cache['ln2'][i]]}")
        best_id = max(range(self.vocab_size), key=lambda k: cache["probs"][-1][k])
        print(f"\nPredicted next token: '{self.tokenizer.id_to_token[best_id]}' "
              f"(p={cache['probs'][-1][best_id]:.4f})")

    def show_attention_scores(self, sentence):
        """Prints the causal attention weight matrix for `sentence` as a small table."""
        words, ids, cache = self._run_and_trace(sentence)
        n = len(ids)
        header = "        " + "".join(f"{w:>10s}" for w in words)
        print(f"\nAttention weights for '{sentence}' (rows=query, cols=key):")
        print(header)
        for i in range(n):
            row = "".join(f"{cache['attn_weights'][i][j]:10.4f}" for j in range(n))
            print(f"{words[i]:>8s}{row}")

    def show_hidden_activations(self, sentence):
        """Prints the feed-forward hidden-layer activations for each position."""
        words, ids, cache = self._run_and_trace(sentence)
        print(f"\nFeed-forward hidden activations for '{sentence}':")
        for i, w in enumerate(words):
            print(f"  {w:>12s}: " + " ".join(f"{v:6.3f}" for v in cache["h"][i]))

    def show_output_scores(self, sentence, top_k=5):
        """Prints the top-k output logits/probabilities predicted from the last position."""
        words, ids, cache = self._run_and_trace(sentence)
        probs = cache["probs"][-1]
        logits = cache["logits"][-1]
        ranked = sorted(range(self.vocab_size), key=lambda k: probs[k], reverse=True)[:top_k]
        print(f"\nTop-{top_k} output scores for '{sentence}' (predicting next token):")
        for tid in ranked:
            token = self.tokenizer.id_to_token[tid]
            print(f"  {token:>12s}: logit={logits[tid]:7.3f}  prob={probs[tid]:.4f}")

    # ==================================================================
    # SECTION 5 : RESEARCH UTILITIES
    # ==================================================================
    # Tools for actively experimenting on a trained model: editing single
    # weights, silencing neurons, zeroing out whole layers, and comparing
    # how predictions shift as a result.
    # ==================================================================

    def change_single_weight(self, layer, row, col, new_value):
        """Directly overwrites a single entry W[row][col] of a named weight matrix."""
        registry = self._weight_registry()
        if layer not in registry:
            print(f"Unknown layer '{layer}'. Known layers: {list(registry.keys())}")
            return
        old_value = registry[layer][row][col]
        registry[layer][row][col] = new_value
        print(f"{layer}[{row}][{col}]: {old_value:.4f} -> {new_value:.4f}")

    def change_embedding(self, token, index, new_value):
        """Directly overwrites a single dimension of a token's embedding vector."""
        if token not in self.tokenizer.token_to_id:
            print(f"'{token}' is not in the vocabulary.")
            return
        tid = self.tokenizer.token_to_id[token]
        old_value = self.token_embedding[tid][index]
        self.token_embedding[tid][index] = new_value
        print(f"embedding['{token}'][{index}]: {old_value:.4f} -> {new_value:.4f}")

    def disable_neuron(self, layer, neuron):
        """
        Forces a hidden unit's activation to zero on every forward pass,
        as if it had been pruned. Currently supported for the feed-forward
        hidden layer: disable_neuron('ffn', neuron_index).
        """
        self.disabled_neurons.setdefault(layer, set()).add(neuron)
        print(f"Neuron {neuron} in layer '{layer}' disabled.")

    def enable_neuron(self, layer, neuron):
        """Re-enables a previously disabled neuron."""
        if layer in self.disabled_neurons:
            self.disabled_neurons[layer].discard(neuron)
        print(f"Neuron {neuron} in layer '{layer}' enabled.")

    def zero_layer(self, layer):
        """
        Zeroes out every weight in a named layer (backing up the original
        values first so restore_layer() can undo it).
        """
        registry = self._weight_registry()
        if layer not in registry:
            print(f"Unknown layer '{layer}'. Known layers: {list(registry.keys())}")
            return
        W = registry[layer]
        self._layer_backups[layer] = [list(row) for row in W]
        for row in W:
            for j in range(len(row)):
                row[j] = 0.0
        print(f"Layer '{layer}' zeroed out (backup saved).")

    def restore_layer(self, layer):
        """Restores a layer previously zeroed by zero_layer()."""
        if layer not in self._layer_backups:
            print(f"No backup found for layer '{layer}'. Nothing to restore.")
            return
        W = self._weight_registry()[layer]
        backup = self._layer_backups.pop(layer)
        for i in range(len(W)):
            for j in range(len(W[i])):
                W[i][j] = backup[i][j]
        print(f"Layer '{layer}' restored from backup.")

    def compare_predictions(self, sentence_before, sentence_after):
        """
        Runs two sentences through the (current) model side by side and
        prints their predicted next tokens with probabilities -- useful
        for comparing behaviour before/after editing weights, or simply
        comparing how the model handles two different prompts.
        """
        _, _, cache_a = self._run_and_trace(sentence_before)
        _, _, cache_b = self._run_and_trace(sentence_after)
        probs_a, probs_b = cache_a["probs"][-1], cache_b["probs"][-1]
        best_a = max(range(self.vocab_size), key=lambda k: probs_a[k])
        best_b = max(range(self.vocab_size), key=lambda k: probs_b[k])
        print(f"\n{'Prompt':20s} {'Prediction':15s} {'Prob':>6s}")
        print(f"{sentence_before:20s} {self.tokenizer.id_to_token[best_a]:15s} {probs_a[best_a]:6.4f}")
        print(f"{sentence_after:20s} {self.tokenizer.id_to_token[best_b]:15s} {probs_b[best_b]:6.4f}")

    def gradient_report(self, corpus_lines):
        """
        Runs one forward+backward pass over every example in corpus_lines
        (without updating any parameters) and prints summary statistics
        of gradient magnitude per parameter group -- useful for spotting
        vanishing or exploding gradients.
        """
        examples = self._prepare_training_examples(corpus_lines)
        accum = self._zero_grads()
        for token_ids, targets in examples:
            cache = self.forward(token_ids)
            grads, _, _ = self.backward(cache, targets)
            for key in accum:
                if key in ("token_embedding", "positional_embedding"):
                    for i in range(len(accum[key])):
                        vec_accum(accum[key][i], grads[key][i])
                elif isinstance(accum[key][0], list):
                    mat_accum(accum[key], grads[key])
                else:
                    vec_accum(accum[key], grads[key])

        print(f"\nGradient magnitude report (summed |grad| over {len(examples)} examples):")
        for key, value in accum.items():
            if key in ("token_embedding", "positional_embedding"):
                flat = [v for vec in value for v in vec]
            elif isinstance(value[0], list):
                flat = [v for row in value for v in row]
            else:
                flat = value
            mean_abs = sum(abs(v) for v in flat) / len(flat)
            max_abs = max(abs(v) for v in flat)
            print(f"  {key:22s} mean|grad|={mean_abs:10.6f}  max|grad|={max_abs:10.6f}")

    def weight_statistics(self):
        """Prints mean / std / min / max for every weight matrix."""
        print("\nWeight statistics:")
        for name, W in self._weight_registry().items():
            flat = [v for row in W for v in row]
            mean = sum(flat) / len(flat)
            var = sum((v - mean) ** 2 for v in flat) / len(flat)
            std = math.sqrt(var)
            print(f"  {name:8s} mean={mean:8.4f}  std={std:8.4f}  "
                  f"min={min(flat):8.4f}  max={max(flat):8.4f}")

    def embedding_statistics(self):
        """Prints mean / std / min / max for the token and positional embedding tables."""
        print("\nEmbedding statistics:")
        for name, table in (("token_embedding", self.token_embedding),
                             ("positional_embedding", self.positional_embedding)):
            flat = [v for vec in table for v in vec]
            mean = sum(flat) / len(flat)
            var = sum((v - mean) ** 2 for v in flat) / len(flat)
            std = math.sqrt(var)
            print(f"  {name:22s} mean={mean:8.4f}  std={std:8.4f}  "
                  f"min={min(flat):8.4f}  max={max(flat):8.4f}")

    # ==================================================================
    # SECTION 6 : EXPLAIN MODE
    # ==================================================================

    def explain_prediction(self, sentence):
        """
        A narrated, human-readable walk-through of how the model turns
        `sentence` into a prediction: tokens -> IDs -> embedding -> attention
        -> hidden neurons -> output scores -> predicted token.
        """
        words, ids, cache = self._run_and_trace(sentence)
        n = len(ids)
        last = n - 1
        probs = cache["probs"][last]
        best_id = max(range(self.vocab_size), key=lambda k: probs[k])

        print(f"\nInput\n  {sentence}")
        print(f"\nToken IDs\n  {dict(zip(words, ids))}")
        print(f"\nEmbedding (last token '{words[last]}')\n  "
              f"{[round(v, 3) for v in cache['e'][last]]}")
        print(f"\nAttention (last token attends to):")
        for j in range(n):
            print(f"  {words[j]:>12s}: weight={cache['attn_weights'][last][j]:.4f}")
        print(f"\nHidden neurons (feed-forward activations for last token)\n  "
              f"{[round(v, 3) for v in cache['h'][last]]}")
        print(f"\nOutput scores (top 5)")
        ranked = sorted(range(self.vocab_size), key=lambda k: probs[k], reverse=True)[:5]
        for tid in ranked:
            print(f"  {self.tokenizer.id_to_token[tid]:>12s}: {probs[tid]:.4f}")
        print(f"\nPredicted token\n  {self.tokenizer.id_to_token[best_id]}")


# ==============================================================================
# SECTION 7 : DATASET
# ==============================================================================
# A tiny "country capital" next-token-prediction corpus. Each line is one
# training sequence: "<Country> capital <Capital_City>".
# ==============================================================================

DATASET = [
    "India capital New_Delhi",
    "France capital Paris",
    "Japan capital Tokyo",
    "Germany capital Berlin",
    "Italy capital Rome",
    "China capital Beijing",
    "Canada capital Ottawa",
    "Brazil capital Brasilia",
    "Egypt capital Cairo",
    "Australia capital Canberra",
]


# ==============================================================================
# SECTION 8 : MAIN
# ==============================================================================

if __name__ == "__main__":
    MODEL_FILE = "genesis_model.pkl"

    print("=" * 70)
    print("GENESIS MICRO LM -- a fully-manual, fully-inspectable language model")
    print("=" * 70)

    # 1. Build the vocabulary
    tokenizer = Tokenizer()
    tokenizer.build_vocabulary(DATASET)
    print(f"\n[VOCAB] {tokenizer.vocab_size} tokens: {sorted(tokenizer.token_to_id.keys())}")

    # 2. Initialize the model
    model = GenesisMicroLM(tokenizer)

    # 3. Train the model
    print()
    model.train(DATASET, epochs=400, lr=0.15, print_every=50)

    # 4. Save the model
    print()
    model.save_model(MODEL_FILE)

    # 5. Load the model back (into a fresh instance, to prove persistence works)
    reloaded_tokenizer = Tokenizer()
    reloaded_model = GenesisMicroLM(reloaded_tokenizer)
    reloaded_model.load_model(MODEL_FILE)

    # 6. Predict a few examples with the reloaded model
    print("\n[PREDICT] using the reloaded model:")
    for prompt in ["India capital", "France capital", "Japan capital"]:
        result = reloaded_model.predict(prompt)
        print(f"  {prompt:20s} -> {result}")

    # A quick look under the hood, using the inspector, before handing
    # control to the user:
    print("\n[INSPECT] attention for 'India capital':")
    reloaded_model.show_attention_scores("India capital")

    # 7. Interactive mode
    print("\n" + "=" * 70)
    print("Interactive mode. Type a prompt like 'India capital' and press Enter.")
    print("Other commands: 'trace <sentence>', 'explain <sentence>', 'quit'")
    print("=" * 70)
    while True:
        try:
            line = input("\n> ").strip()
        except EOFError:
            break
        if not line:
            continue
        if line.lower() in ("quit", "exit"):
            break
        if line.lower().startswith("trace "):
            reloaded_model.trace_prediction(line[len("trace "):].strip())
            continue
        if line.lower().startswith("explain "):
            reloaded_model.explain_prediction(line[len("explain "):].strip())
            continue
        try:
            print(reloaded_model.predict(line))
        except KeyError as e:
            print(f"Unknown token: {e}. Try a prompt built from the training vocabulary.")
