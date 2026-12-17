"""Check your pen-and-paper worksheet (learn.md, Phase 12). One training step on the tiny hand-wired model."""
import numpy as np

np.set_printoptions(precision=3, suppress=True)

# Rebuild the tiny model from Phase 8: digits {0,1}, 2 seats, D = 4
E = np.array([[1, 0, 0, 0],
              [0, 1, 0, 0]], dtype=float)
P = np.array([[0, 0, 1, 0],
              [0, 0, 0, 1]], dtype=float)
Wq = np.zeros((4, 4))
Wq[2, 3] = 8
Wq[3, 2] = 8
Wk = np.zeros((4, 4))
Wk[2, 2] = 1
Wk[3, 3] = 1
Wv = np.zeros((4, 4))
Wv[0, 0] = 2
Wv[1, 1] = 2
Wo = np.zeros((4, 2))
Wo[0, 0] = 1
Wo[1, 1] = 1


def softmax(z):
    e = np.exp(z - np.max(z))
    return e / np.sum(e)


def softmax_rows(m):
    out = np.zeros(m.shape)
    for i in range(m.shape[0]):
        out[i] = softmax(m[i])
    return out


tokens = np.array([1, 0])
target = np.array([0, 1])
x = E[tokens] + P
a = softmax_rows((x @ Wq) @ (x @ Wk).T / 2)
h = x + a @ (x @ Wv)
probs = softmax_rows(h @ Wo)
print("Part A  forward, position 0")
print("  h[0]      =", h[0])
print("  logits[0] =", (h @ Wo)[0], "  probs[0] =", probs[0])
print("  loss[0]   = -ln(p[correct]) =", round(-np.log(probs[0, target[0]]), 3))

print("\nPart B  backward, position 0 only")
onehot = np.zeros(2)
onehot[target[0]] = 1
dlogits = probs[0] - onehot
print("  dlogits   = probs - onehot =", dlogits)
dWo = np.outer(h[0], dlogits)
print("  dWo = outer(h[0], dlogits) =\n", dWo)

print("\nPart C  update with lr = 0.5")
Wo_new = Wo - 0.5 * dWo
print("  Wo_new =\n", Wo_new)
p_new = softmax(h[0] @ Wo_new)
print("  new logits[0] =", h[0] @ Wo_new, "  new probs[0] =", p_new)
print("  new loss[0]   =", round(-np.log(p_new[target[0]]), 3), " (was", round(-np.log(probs[0, target[0]]), 3), ") -> less wrong!")
