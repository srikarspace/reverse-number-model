import numpy as np
from model import softmax_rows

E = np.array([[1, 0, 0, 0],
              [0, 1, 0, 0]], dtype=float)      # dtype=float -> decimal numbers

P = np.array([[0, 0, 1, 0],
              [0, 0, 0, 1]], dtype=float)

Wq = np.zeros((4, 4)) # where
Wq[2, 3] = 8
Wq[3, 2] = 8

Wk = np.zeros((4, 4)) # where
Wk[2, 2] = 1
Wk[3, 3] = 1

Wv = np.zeros((4, 4)) # what
Wv[0, 0] = 2
Wv[1, 1] = 2

Wo = np.zeros((4, 2)) # what
Wo[0, 0] = 1
Wo[1, 1] = 1

tokens = np.array([0, 1])
x = E[tokens] + P
q = x @ Wq
k = x @ Wk
v = x @ Wv

scores = q @ k.T / np.sqrt(4)
a = softmax_rows(scores)
att = a @ v
h = x + att
logits = h @ Wo
print(a)
print(np.argmax(logits, axis=1))

