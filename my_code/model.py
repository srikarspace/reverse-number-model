import numpy as np

V = 10   # digits 0..9
T = 8    # 8 seats
D = 16   # 16 numbers per digit

def softmax_sub(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()

def softmax_rows(m):
    max = []
    for i in range(len(m)):
        max.append(softmax_sub(m[i]))
    return max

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

if __name__ == "__main__":                       # only runs when you run THIS file
    params = init_params(0)
    tokens = np.array([4, 7, 4, 9, 6, 3, 5, 8])
    logits, saved = forward(params, tokens)
    print("input:", to_text(tokens))
    print("knobs:", count_params(params))
    print("logits shape:", logits.shape)
    print("guess with random knobs:", to_text(predict(params, tokens)))