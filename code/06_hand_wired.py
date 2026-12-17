"""Step 8 — Build a reversing transformer BY HAND (no training).

Idea: give every vector separate "drawers":
    drawers 0 .. V-1        : which digit am I?   (a 1 in drawer d means "I am digit d")
    drawers V .. V+T-1      : which seat am I in? (a 1 in drawer V+i means "I sit in seat i")
Then set the knobs so seat i ASKS FOR seat T-1-i (its mirror).
"""
import numpy as np

np.set_printoptions(precision=3, suppress=True)


def softmax(z):
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.sum(e)


def softmax_rows(m):
    out = np.zeros(m.shape)
    for i in range(m.shape[0]):
        out[i] = softmax(m[i])
    return out


def to_text(digits):
    text = ""
    for d in digits:
        text = text + str(d)
    return text


def build(V, T, score=4.0):
    D = V + T
    c = score * np.sqrt(D)      # so that after dividing by sqrt(D) the matching score is exactly `score`

    E = np.zeros((V, D))
    for d in range(V):
        E[d, d] = 1             # digit d -> a 1 in drawer d

    P = np.zeros((T, D))
    for i in range(T):
        P[i, V + i] = 1         # seat i -> a 1 in drawer V+i

    Wq = np.zeros((D, D))
    for i in range(T):
        mirror = T - 1 - i
        Wq[V + i, V + mirror] = c          # "I'm in seat i" -> question "I want seat mirror" (loud!)

    Wk = np.zeros((D, D))
    for j in range(T):
        Wk[V + j, V + j] = 1               # name tag: "I'm in seat j"

    Wv = np.zeros((D, D))
    for d in range(V):
        Wv[d, d] = 2                       # package: my digit, doubled (so it beats the residual)

    Wo = np.zeros((D, V))
    for d in range(V):
        Wo[d, d] = 1                       # read the digit drawers out as scores

    return {"E": E, "P": P, "Wq": Wq, "Wk": Wk, "Wv": Wv, "Wo": Wo}


def show(name, value):
    print(f"\n{name}\n{value}")


def forward(p, tokens, verbose=False):
    D = p["E"].shape[1]
    x = p["E"][tokens] + p["P"]
    q = x @ p["Wq"]
    k = x @ p["Wk"]
    v = x @ p["Wv"]
    scores = q @ k.T / np.sqrt(D)
    a = softmax_rows(scores)
    att = a @ v
    h = x + att
    logits = h @ p["Wo"]
    probs = softmax_rows(logits)
    if verbose:
        show("x = E[tokens] + P", x)
        show("q = x @ Wq", q)
        show("k = x @ Wk", k)
        show("v = x @ Wv", v)
        show("scores = q @ k.T / sqrt(D)", scores)
        show("a = softmax(scores)", a)
        show("att = a @ v", att)
        show("h = x + att", h)
        show("logits = h @ Wo", logits)
        show("probs = softmax(logits)", probs)
    return np.argmax(logits, axis=1)


# ---- Tiny version for pen & paper: digits {0,1}, 2 seats, D = 4 ----
p = build(V=2, T=2)
for name in p:
    print(f"{name} =\n{p[name]}")
tokens = np.array([1, 0])
print("\n========== input", tokens)
print("\nprediction:", forward(p, tokens, verbose=True), " expected:", tokens[::-1])

# ---- Full size: 10 digits, 8 seats ----
p = build(V=10, T=8)
rng = np.random.default_rng(0)
perfect = 0
for attempt in range(1000):
    t = rng.integers(0, 10, 8)
    guess = forward(p, t)
    if np.all(guess == t[::-1]):
        perfect = perfect + 1
print(f"\nfull-size hand-wired model: {perfect}/1000 sequences reversed perfectly")
print("example: 47496358 ->", to_text(forward(p, np.array([4, 7, 4, 9, 6, 3, 5, 8]))))
