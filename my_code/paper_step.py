import numpy as np
from model import softmax_sub

np.set_printoptions(precision=3, suppress=True)

Wo = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
h0 = np.array([1.964, 1.036, 1.0, 0.0])
correct = 0
lr = 0.5

probs = softmax_sub(h0 @ Wo)
onehot = np.zeros(2)
onehot[correct] = 1

dlogits = probs - onehot

dWo = np.zeros((4, 2))
for i in range(4):                    # each input number
    for j in range(2):                # each digit
        dWo[i, j] = h0[i] * dlogits[j]
print(dWo)

Wo_new = Wo - lr * dWo
print(Wo_new)

logits = h0 @ Wo_new
print(logits)

new_probs = softmax_sub(logits)
print(new_probs)

print("old loss:", round(-np.log(probs[correct]), 3))
print("new loss:", round(-np.log(new_probs[correct]), 3))
