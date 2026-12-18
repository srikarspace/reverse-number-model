import numpy as np

V = 10   # digits 0..9
T = 8    # 8 seats
D = 16   # 16 numbers per digit

def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()

def softmax_rows(m):
    out = np.zeros(m.shape)
    for i in range(m.shape[0]):
        out[i] = softmax(m[i])
    return out

def to_text(numbers):
    txt = ""
    for d in numbers:
        txt += str(d)
    return txt

def init_params(seed=0):
    rng = np.random.default_rng(seed)
    s = 1 / np.sqrt(D)                           # 0.25: keeps the starting knobs small
    params = {}
    params["E"] = rng.normal(0, 1, (V, D)) * s   # 10 x 16
    params["P"] = rng.normal(0, 1, (T, D)) * s   # 8 x 16
    params["Wq"] = rng.normal(0, 1, (D, D)) * s  # 16 x 16
    params["Wk"] = rng.normal(0, 1, (D, D)) * s  # 16 x 16
    params["Wv"] = rng.normal(0, 1, (D, D)) * s  # 16 x 16
    params["Wo"] = rng.normal(0, 1, (D, V)) * s  # 16 x 10
    return params

def count_params(params):
    total = 0
    for name in params:
        total = total + params[name].size        # .size = how many numbers are in the grid
    return total

def forward(params, tokens):
    E = params["E"]
    P = params["P"]
    Wq = params["Wq"]
    Wk = params["Wk"]
    Wv = params["Wv"]
    Wo = params["Wo"]

    x = E[tokens] + P
    q = x @ Wq
    k = x @ Wk
    v = x @ Wv
    scores = q @ k.T / np.sqrt(D)
    a = softmax_rows(scores)
    att = a @ v
    h = x + att
    logits = h @ Wo
    saved = {"x": x, "q": q, "k": k, "v": v, "a": a, "h": h} 
    return logits, saved

def predict(params, tokens):
    logits, saved = forward(params, tokens)
    return np.argmax(logits, axis=1) 

def loss_and_grads(params, tokens, targets):
    Wq = params["Wq"]
    Wk = params["Wk"]
    Wv = params["Wv"]
    Wo = params["Wo"]
    logits, s = forward(params, tokens)          # s = the saved in-between values
    probs = softmax_rows(logits)

    # ----- loss -----
    loss = 0
    for i in range(T):
        loss = loss - np.log(probs[i, targets[i]])
    loss = loss / T

    # ----- blame, in reverse order -----
    # Rule 1: softmax + loss -> probs - onehot
    dlogits = probs.copy()
    for i in range(T):
        dlogits[i, targets[i]] = dlogits[i, targets[i]] - 1     # Rule 1: probs - onehot
    dlogits = dlogits / T

    # Rule 2: logits = h @ Wo
    dWo = s["h"].T @ dlogits
    dh = dlogits @ Wo.T

    # Rule 3:  h = x + att
    dx = dh.copy()
    datt = dh

    # Rule 2:  att = a @ v
    da = datt @ s["v"].T
    dv = s["a"].T @ datt

    # Rule 4:  a = softmax(scores)
    a = s["a"]
    dscores = np.zeros((T, T))
    for i in range(T):
        dscores[i] = a[i] * (da[i] - np.sum(da[i] * a[i]))
    dscores = dscores / np.sqrt(D)

    # Rule 2:  scores = q @ k.T
    dq = dscores @ s["k"]
    dk = dscores.T @ s["q"]

    # Rule 2:  q = x @ Wq,  k = x @ Wk,  v = x @ Wv
    dWq = s["x"].T @ dq 
    dWk = s["x"].T @ dk 
    dWv = s["x"].T @ dv
    dx = dx + dq @ Wq.T + dk @ Wk.T + dv @ Wv.T

    # Rule 5:  x = E[tokens] + P  -> each seat's blame goes into the row it used
    dE = np.zeros(params["E"].shape)
    for i in range(T):
        dE[tokens[i]] = dE[tokens[i]] + dx[i]
    dP = dx

    grads = {"E": dE, "P": dP, "Wq": dWq, "Wk": dWk, "Wv": dWv, "Wo": dWo}
    return loss, grads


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


def save(params, path):
    np.savez(path, **params)        # ** = save every name in the dictionary


def load(path):
    data = np.load(path)
    params = {}
    for name in data.files:
        params[name] = data[name]
    return params

if __name__ == "__main__":                       # only runs when you run THIS file
    params = init_params(0)
    tokens = np.array([4, 7, 4, 9, 6, 3, 5, 8])
    logits, saved = forward(params, tokens)
    print("input:", to_text(tokens))
    print("knobs:", count_params(params))
    print("logits:", logits)
    print("logits shape:", logits.shape)
    print("guess with random knobs:", to_text(predict(params, tokens)))