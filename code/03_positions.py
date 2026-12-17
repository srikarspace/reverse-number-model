"""Step 3 — Positional encoding: telling the model WHERE each digit is."""
import numpy as np

T, D = 8, 4

# (a) Sinusoidal encoding from "Attention Is All You Need" (pure trigonometry, nothing learned)
def sinusoidal(T, D):
    P = np.zeros((T, D))
    for pos in range(T):
        for i in range(0, D, 2):
            angle = pos / (10000 ** (i / D))
            P[pos, i] = np.sin(angle)
            P[pos, i + 1] = np.cos(angle)
    return P

np.set_printoptions(precision=3, suppress=True)
P = sinusoidal(T, D)
print("Sinusoidal P (row = position, 4 columns = sin, cos, sin(slow), cos(slow)):")
print(P)

# By hand: position 1, column 0 is sin(1 / 10000^0) = sin(1 radian)
print("\ncheck by hand: sin(1) =", round(np.sin(1), 3), " cos(1) =", round(np.cos(1), 3))
print("position 2, col 2: sin(2/100) =", round(np.sin(2 / 100), 3))

# (b) Learned encoding (what the video's model uses): just another random table we train
rng = np.random.default_rng(0)
P_learned = np.round(rng.normal(0, 1, (T, D)) * 0.25, 2)
print("\nLearned P starts random, training shapes it:")
print(P_learned)

# Add position to token (E is the same table as step 2): same digit, different place -> different vector
E = np.round(np.random.default_rng(0).normal(0, 1, (10, D)), 2)
tokens = np.array([4, 7, 4, 9])
x = E[tokens] + P[:4]
print("\nx = E[tokens] + P   for tokens", tokens)
print(x)
print("Row 0 and row 2 are both digit 4, but now they differ (they know their position).")
