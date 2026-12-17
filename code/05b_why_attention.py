"""Phase 6b — Why attention matters: reverse 3 digits with real numbers you can follow.

3 seats hold the digits 5, 2, 9. Goal: output 9, 2, 5.
(No sqrt(D) here, to keep the paper math simple.)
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


# Name tags: "I am seat j"  (row j has a 1 in column j)
k = np.array([[1, 0, 0],
              [0, 1, 0],
              [0, 0, 1]])

# Questions: seat i asks for its mirror seat 2-i, loudly (5)
q = np.array([[0, 0, 5],     # seat 0: "I want seat 2"
              [0, 5, 0],     # seat 1: "I want seat 1" (the middle is its own mirror)
              [5, 0, 0]])    # seat 2: "I want seat 0"


def attend(digits, q):
    v = np.array(digits)            # packages: each seat hands over its digit
    scores = q @ k.T                # question . name tag
    a = softmax_rows(scores)        # -> percentages
    out = a @ v                     # blend the packages
    return a, out


digits = [5, 2, 9]
a, out = attend(digits, q)
print("input digits    :", digits)
print("\nattention weights a (row = seat asking, column = seat looked at):\n", a)
print("\nout = a @ v     :", out)
print("rounded         :", np.round(out).astype(int), "  <- reversed!")
print(f"\nseat 0 by hand: {a[0, 0]:.3f}*5 + {a[0, 1]:.3f}*2 + {a[0, 2]:.3f}*9 = {out[0]:.3f}")

# Same knobs, different digits: the knobs store WHERE to look, not the answer
a, out = attend([1, 7, 3], q)
print("\nsame knobs, input [1, 7, 3] ->", np.round(out).astype(int))

# Without attention, each seat only knows its own digit
print("\nNO attention (each seat keeps its own digit):", digits, "  <- not reversed")

# Blurry attention: every question is zero -> every seat looks at everyone equally
a, out = attend(digits, np.zeros((3, 3)))
print("BLURRY attention (q = 0):\n", a)
print("out:", out, "  <- everyone gets the average 5.33, which is useless")
