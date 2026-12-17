"""Step 5 — Self-attention on 3 tokens with tiny numbers you can check by hand."""
import numpy as np

np.set_printoptions(precision=3, suppress=True)


def softmax(z):
    """Scores -> percentages (for one list of scores)."""
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.sum(e)


def softmax_rows(m):
    """Softmax on every row of a grid, one row at a time."""
    out = np.zeros(m.shape)
    for i in range(m.shape[0]):
        out[i] = softmax(m[i])
    return out


# 3 tokens, each already embedded into D = 2 numbers
x = np.array([[1.0, 0.0],
              [0.0, 1.0],
              [1.0, 1.0]])
D = x.shape[1]

# Three small weight matrices (in a real model these are learned)
Wq = np.array([[1.0, 0.0],
               [0.0, 2.0]])
Wk = np.array([[0.0, 1.0],
               [1.0, 0.0]])
Wv = np.array([[1.0, 1.0],
               [0.0, 2.0]])

q = x @ Wq;  print("Q = x @ Wq\n", q)
k = x @ Wk;  print("K = x @ Wk\n", k)
v = x @ Wv;  print("V = x @ Wv\n", v)

scores = q @ k.T / np.sqrt(D)
print("\nscores = Q @ K^T / sqrt(2)   (row i = how much token i likes each token j)\n", scores)

a = softmax_rows(scores)
print("\nattention weights = softmax of each row (each row sums to 1)\n", a)
print("row sums:", a.sum(axis=1))

out = a @ v
print("\noutput = weights @ V  (each row is a weighted average of the V rows)\n", out)
w = np.round(a[0], 3)
print(f"\nrow 0 by hand: {w[0]}*{v[0]} + {w[1]}*{v[1]} + {w[2]}*{v[2]} =", np.round(w @ v, 3))
