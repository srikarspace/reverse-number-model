import numpy as np

np.set_printoptions(precision=3, suppress=True)

def softmax_sub(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()

def softmax_rows(m):
    max = []
    for i in range(len(m)):
        max.append(softmax_sub(m[i]))
    return max

x = np.array([[1.0, 0.0],
              [0.0, 1.0],
              [1.0, 1.0]])
Wq = np.array([[1.0, 0.0], [0.0, 2.0]])
Wk = np.array([[0.0, 1.0], [1.0, 0.0]])
Wv = np.array([[1.0, 1.0], [0.0, 2.0]])
D = 2

q = x @ Wq
k = x @ Wk
v = x @ Wv

scores = q @ k.T / np.sqrt(D)
softmax = softmax_rows(scores)
attention = softmax @ v
print(attention)