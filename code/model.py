"""
model.py — the complete tiny transformer that learns to reverse 8 digits.

Same shape as the "Attention 11" model from the video:
    1 layer, 1 attention head, 16 numbers per digit, 8 digits, 10 possible digits
    E + P -> attention (Wq, Wk, Wv) -> residual -> Wo -> softmax
    total knobs (parameters) = 1216

Written in simple Python: the model handles ONE example (8 digits) at a time.
batch_loss_and_grads() at the bottom loops over many examples and averages them.
"""
import numpy as np

V = 10   # vocabulary size: digits 0..9
T = 8    # sequence length: 8 digits
D = 16   # each digit is described by 16 numbers


# ---------------------------------------------------------------- helpers

def softmax(z):
    """Scores -> percentages that add up to 1 (for ONE list of scores)."""
    z = z - np.max(z)            # subtract the biggest score so exp() never gets huge
    e = np.exp(z)
    return e / np.sum(e)


def softmax_rows(m):
    """Apply softmax to every row of a grid, one row at a time."""
    out = np.zeros(m.shape)
    for i in range(m.shape[0]):
        out[i] = softmax(m[i])
    return out


def to_text(digits):
    """[8, 5, 3] -> "853" """
    text = ""
    for d in digits:
        text = text + str(d)
    return text


# ---------------------------------------------------------------- the knobs

def init_params(seed=0):
    """Make all 6 knob grids, filled with small random numbers."""
    rng = np.random.default_rng(seed)
    s = 1 / np.sqrt(D)                           # = 0.25, keeps the starting numbers small
    params = {}
    params["E"] = rng.normal(0, 1, (V, D)) * s   # digit dictionary   10 x 16 = 160
    params["P"] = rng.normal(0, 1, (T, D)) * s   # seat badges         8 x 16 = 128
    params["Wq"] = rng.normal(0, 1, (D, D)) * s  # question maker     16 x 16 = 256
    params["Wk"] = rng.normal(0, 1, (D, D)) * s  # name-tag maker     16 x 16 = 256
    params["Wv"] = rng.normal(0, 1, (D, D)) * s  # package maker      16 x 16 = 256
    params["Wo"] = rng.normal(0, 1, (D, V)) * s  # translator         16 x 10 = 160
    return params


def count_params(params):
    total = 0
    for name in params:
        total = total + params[name].size
    return total


# ---------------------------------------------------------------- forward: make a guess

def forward(params, tokens):
    """tokens: 8 digits. Returns logits (8 x 10) and the in-between values (needed for backward)."""
    E = params["E"]
    P = params["P"]
    Wq = params["Wq"]
    Wk = params["Wk"]
    Wv = params["Wv"]
    Wo = params["Wo"]

    x = E[tokens] + P                  # (8,16)  look up each digit's row, add seat badges
    q = x @ Wq                         # (8,16)  questions
    k = x @ Wk                         # (8,16)  name tags
    v = x @ Wv                         # (8,16)  packages
    scores = q @ k.T / np.sqrt(D)      # (8,8)   how well each question matches each name tag
    a = softmax_rows(scores)           # (8,8)   percentages, each row adds up to 1
    att = a @ v                        # (8,16)  each seat's mix of packages
    h = x + att                        # (8,16)  residual: keep your notes + add the new stuff
    logits = h @ Wo                    # (8,10)  a score for each digit, at each seat

    saved = {"x": x, "q": q, "k": k, "v": v, "a": a, "h": h}
    return logits, saved


def predict(params, tokens):
    logits, saved = forward(params, tokens)
    return np.argmax(logits, axis=1)   # for each seat (row), the digit with the highest score


# ---------------------------------------------------------------- loss + backward: blame

def loss_and_grads(params, tokens, targets):
    """Loss for ONE example, and the gradient (blame) for every knob."""
    Wq = params["Wq"]
    Wk = params["Wk"]
    Wv = params["Wv"]
    Wo = params["Wo"]
    logits, s = forward(params, tokens)
    probs = softmax_rows(logits)

    # ----- loss: -ln(percentage on the correct digit), averaged over the 8 seats -----
    loss = 0
    for i in range(T):
        loss = loss - np.log(probs[i, targets[i]])
    loss = loss / T

    # ----- backward: the forward lines in reverse order -----
    # Rule 1: softmax + loss -> probs - onehot
    dlogits = probs.copy()
    for i in range(T):
        dlogits[i, targets[i]] = dlogits[i, targets[i]] - 1
    dlogits = dlogits / T                       # because we averaged over 8 seats

    # Rule 2: logits = h @ Wo
    dWo = s["h"].T @ dlogits
    dh = dlogits @ Wo.T

    # Rule 3: h = x + att  -> blame is copied to both sides
    dx = dh.copy()
    datt = dh

    # Rule 2: att = a @ v
    da = datt @ s["v"].T
    dv = s["a"].T @ datt

    # Rule 4: a = softmax(scores), one row at a time
    a = s["a"]
    dscores = np.zeros((T, T))
    for i in range(T):
        dscores[i] = a[i] * (da[i] - np.sum(da[i] * a[i]))
    dscores = dscores / np.sqrt(D)

    # Rule 2: scores = q @ k.T
    dq = dscores @ s["k"]
    dk = dscores.T @ s["q"]

    # Rule 2: q = x @ Wq,  k = x @ Wk,  v = x @ Wv
    dWq = s["x"].T @ dq
    dWk = s["x"].T @ dk
    dWv = s["x"].T @ dv
    dx = dx + dq @ Wq.T + dk @ Wk.T + dv @ Wv.T

    # Rule 5: x = E[tokens] + P  -> each seat's blame goes into the row it used
    dE = np.zeros(params["E"].shape)
    for i in range(T):
        dE[tokens[i]] = dE[tokens[i]] + dx[i]
    dP = dx

    grads = {"E": dE, "P": dP, "Wq": dWq, "Wk": dWk, "Wv": dWv, "Wo": dWo}
    return loss, grads


def batch_loss_and_grads(params, many_tokens, many_targets):
    """Run loss_and_grads on every example in a batch and average the results."""
    B = len(many_tokens)
    total_loss = 0
    total_grads = {}
    for name in params:
        total_grads[name] = np.zeros(params[name].shape)

    for b in range(B):
        loss, grads = loss_and_grads(params, many_tokens[b], many_targets[b])
        total_loss = total_loss + loss / B
        for name in grads:
            total_grads[name] = total_grads[name] + grads[name] / B

    return total_loss, total_grads


# ---------------------------------------------------------------- save / load the brain file

def save(params, path):
    np.savez(path, **params)           # ** = save every name in the dictionary


def load(path):
    data = np.load(path)
    params = {}
    for name in data.files:
        params[name] = data[name]
    return params
