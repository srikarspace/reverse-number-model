import numpy as np
from model import softmax_sub

def numeric_grad(f, arr):
    """For each number in arr: nudge it up and down a teeny bit, measure how much f() changes."""
    eps = 0.00001
    g = np.zeros(arr.shape)
    for i in range(len(arr)):
        old = arr[i]
        arr[i] = old + eps
        up = f()
        arr[i] = old - eps
        down = f()
        arr[i] = old                   # put it back!
        g[i] = (up - down) / (2 * eps)
    return g


logits = np.array([1.0, 2.0, 0.5])
correct = 1


def my_loss():
    return -np.log(softmax_sub(logits)[correct])                          # TODO: -ln of the softmax percentage on the correct option


onehot = np.zeros(3)
onehot[correct] = 1
print("Rule 1 formula :", np.round(softmax_sub(logits) - onehot, 4))
print("numeric        :", np.round(numeric_grad(my_loss, logits), 4))