"""
model_ffn.py — model.py + a FEED-FORWARD block (the part real transformers add after attention).

    h  = x + attention(x)               (same as model.py)
    z  = h @ W1 + b1                    NEW
    r  = relu(z)                        NEW  negative numbers become 0
    h2 = h + r @ W2 + b2                NEW  second residual
    logits = h2 @ Wo

Lines marked NEW are the only differences from model.py.
Check it:  uv run model_ffn.py
"""
import numpy as np
from model import V, T, D, softmax_rows, count_params, save, load, to_text

H = 4 * D   # hidden size of the feed-forward block = 64 (transformers usually use 4 x)


def init_params(seed=0):
    rng = np.random.default_rng(seed)
    s = 1 / np.sqrt(D)
    params = {}
    params["E"] = rng.normal(0, 1, (V, D)) * s
    params["P"] = rng.normal(0, 1, (T, D)) * s
    params["Wq"] = rng.normal(0, 1, (D, D)) * s
    params["Wk"] = rng.normal(0, 1, (D, D)) * s
    params["Wv"] = rng.normal(0, 1, (D, D)) * s
    params["W1"] = rng.normal(0, 1, (D, H)) * s              # NEW 16 x 64
    params["b1"] = np.zeros(H)                               # NEW 64
    params["W2"] = rng.normal(0, 1, (H, D)) / np.sqrt(H)     # NEW 64 x 16
    params["b2"] = np.zeros(D)                               # NEW 16
    params["Wo"] = rng.normal(0, 1, (D, V)) * s
    return params


def forward(params, tokens):
    p = params
    x = p["E"][tokens] + p["P"]
    q = x @ p["Wq"]
    k = x @ p["Wk"]
    v = x @ p["Wv"]
    a = softmax_rows(q @ k.T / np.sqrt(D))
    h = x + a @ v
    z = h @ p["W1"] + p["b1"]                  # NEW (8,64)
    r = np.maximum(z, 0)                       # NEW ReLU
    h2 = h + r @ p["W2"] + p["b2"]             # NEW (8,16)
    logits = h2 @ p["Wo"]
    saved = {"x": x, "q": q, "k": k, "v": v, "a": a, "h": h, "z": z, "r": r, "h2": h2}
    return logits, saved


def predict(params, tokens):
    logits, saved = forward(params, tokens)
    return np.argmax(logits, axis=1)


def loss_and_grads(params, tokens, targets):
    p = params
    logits, s = forward(params, tokens)
    probs = softmax_rows(logits)

    loss = 0
    for i in range(T):
        loss = loss - np.log(probs[i, targets[i]])
    loss = loss / T

    dlogits = probs.copy()
    for i in range(T):
        dlogits[i, targets[i]] = dlogits[i, targets[i]] - 1
    dlogits = dlogits / T

    g = {}
    g["Wo"] = s["h2"].T @ dlogits
    dh2 = dlogits @ p["Wo"].T

    # NEW: backward through the feed-forward block
    dh = dh2.copy()                            # residual path
    g["W2"] = s["r"].T @ dh2
    g["b2"] = np.sum(dh2, axis=0)              # bias blame = incoming blame added up over the seats
    dr = dh2 @ p["W2"].T
    dz = dr * (s["z"] > 0)                     # ReLU passes blame only where z was positive
    g["W1"] = s["h"].T @ dz
    g["b1"] = np.sum(dz, axis=0)
    dh = dh + dz @ p["W1"].T

    # from here on: identical to model.py
    dx = dh.copy()
    a = s["a"]
    da = dh @ s["v"].T
    dv = a.T @ dh
    dscores = np.zeros((T, T))
    for i in range(T):
        dscores[i] = a[i] * (da[i] - np.sum(da[i] * a[i]))
    dscores = dscores / np.sqrt(D)
    dq = dscores @ s["k"]
    dk = dscores.T @ s["q"]
    g["Wq"] = s["x"].T @ dq
    g["Wk"] = s["x"].T @ dk
    g["Wv"] = s["x"].T @ dv
    dx = dx + dq @ p["Wq"].T + dk @ p["Wk"].T + dv @ p["Wv"].T
    g["E"] = np.zeros(p["E"].shape)
    for i in range(T):
        g["E"][tokens[i]] = g["E"][tokens[i]] + dx[i]
    g["P"] = dx
    return loss, g


def batch_loss_and_grads(params, many_tokens, many_targets):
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


if __name__ == "__main__":   # only runs when you do: uv run model_ffn.py
    # gradient check, same idea as 10_gradcheck.py
    rng = np.random.default_rng(1)
    params = init_params(0)
    tokens = rng.integers(0, 10, (4, T))
    targets = tokens[:, ::-1]
    loss, grads = batch_loss_and_grads(params, tokens, targets)
    print("parameters:", count_params(params))
    eps = 1e-5
    for name in params:
        arr = params[name]
        if arr.ndim == 1:                       # biases are 1-D lists
            spot = rng.integers(0, arr.shape[0])
        else:                                   # grids are 2-D
            spot = (rng.integers(0, arr.shape[0]), rng.integers(0, arr.shape[1]))
        old = arr[spot]
        arr[spot] = old + eps
        up, _ = batch_loss_and_grads(params, tokens, targets)
        arr[spot] = old - eps
        down, _ = batch_loss_and_grads(params, tokens, targets)
        arr[spot] = old
        numeric = (up - down) / (2 * eps)
        formula = grads[name][spot]
        err = abs(numeric - formula) / (abs(numeric) + abs(formula) + 1e-12)
        if err < 1e-4:
            verdict = "OK"
        else:
            verdict = "BUG!"
        print(f"{name:2s} relative error {err:.1e}  {verdict}")
