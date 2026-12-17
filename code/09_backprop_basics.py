"""Step 11 — Chain rule + the two gradients every transformer needs.

(1) softmax + loss           ->  gradient for the logits = probs - onehot(correct)
(2) matrix multiply y = x@W  ->  dW = x.T @ dy ,  dx = dy @ W.T
We check both against the "nudge and measure" numeric gradient.
"""
import numpy as np

np.set_printoptions(precision=4, suppress=True)


def softmax(z):
    e = np.exp(z - np.max(z))
    return e / np.sum(e)


def numeric_grad(f, arr, eps=1e-5):
    """Nudge every number in arr up and down a teeny bit; see how much f() changes.
    f is a FUNCTION we pass in (no brackets!) — numeric_grad calls it to get the loss."""
    g = np.zeros(arr.shape)
    if arr.ndim == 1:                          # a plain list of numbers
        for i in range(arr.shape[0]):
            old = arr[i]
            arr[i] = old + eps
            up = f()
            arr[i] = old - eps
            down = f()
            arr[i] = old
            g[i] = (up - down) / (2 * eps)
    else:                                      # a grid: go through every row and column
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                old = arr[i, j]
                arr[i, j] = old + eps
                up = f()
                arr[i, j] = old - eps
                down = f()
                arr[i, j] = old
                g[i, j] = (up - down) / (2 * eps)
    return g


# ---------- (1) softmax + loss ----------
logits = np.array([1.0, 2.0, 0.5])
target = 1                                     # the correct answer is option 1


def loss_from_logits():
    return -np.log(softmax(logits)[target])


p = softmax(logits)
onehot = np.zeros(3)
onehot[target] = 1
print("probs           :", p)
print("probs - onehot  :", p - onehot)
print("numeric gradient:", numeric_grad(loss_from_logits, logits))
print("Reading it: the correct class gets a NEGATIVE gradient -> its score goes UP after the update.")

# ---------- (2) matrix multiply ----------
x = np.array([[1.0, 2.0]])                     # 1 row, 2 numbers
W = np.array([[0.5, -1.0, 0.0],
              [0.2,  0.3, 1.0]])               # 2 in -> 3 out


def loss_from_W():
    y = x @ W
    return -np.log(softmax(y[0])[target])


y = x @ W
dy = np.array([softmax(y[0]) - onehot])        # blame arriving from the loss (Rule 1), as a 1-row grid
print("\ndW formula  x.T @ dy:\n", x.T @ dy)
print("dW numeric:\n", numeric_grad(loss_from_W, W))
print("dx formula  dy @ W.T:", dy @ W.T, "   numeric:", numeric_grad(loss_from_W, x))

# ---------- Chain rule ----------
# L = (3*w + 1)^2.   inner u = 3w+1 (changes 3x as fast as w),  outer L = u^2 (changes 2u x as fast as u)
w = np.array([2.0])


def loss_from_w():
    return (3 * w[0] + 1) ** 2


print("\nchain rule: formula", 2 * (3 * w + 1) * 3, " numeric", numeric_grad(loss_from_w, w))
