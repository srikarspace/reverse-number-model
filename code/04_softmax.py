"""Step 4 — Dot product (similarity) and softmax (scores -> probabilities)."""
import numpy as np

# Dot product: multiply matching entries and add. Big = "pointing the same way".
a = np.array([1, 2])
b = np.array([3, 1])
c = np.array([-2, 1])
print("a.b =", a @ b, "  (1*3 + 2*1)")
print("a.c =", a @ c, "  (1*-2 + 2*1)  -> unrelated")


def softmax(z):
    z = z - z.max()           # safety trick; does not change the answer
    e = np.exp(z)
    return e / e.sum()


scores = np.array([2.0, 1.0, 0.1])
print("\nscores        :", scores)
print("exp(scores)   :", np.round(np.exp(scores), 3))
print("sum of exps   :", round(np.exp(scores).sum(), 3))
print("softmax       :", np.round(softmax(scores), 3), " sum =", softmax(scores).sum())

# Bigger gaps between scores -> more confident (sharper) softmax
for scale in [0.5, 1, 5]:
    print(f"softmax(scores * {scale}) =", np.round(softmax(scores * scale), 3))

# Subtracting the max is safe: softmax(z) == softmax(z - 100)
print("\nsoftmax([1002,1001,1000.1]) =", np.round(softmax(np.array([1002, 1001, 1000.1])), 3))
