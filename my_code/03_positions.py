import numpy as np

V, T, D = 10, 8, 4

# option a
def sinusoidal(T, D):
    P = np.zeros((T,D))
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

# option b
# here we mul with 0.25 so that when we add P with E, E takes bigger position and P takes smaller position
rng = np.random.default_rng(0)
P_learned = np.round(rng.normal(0, 1, (T, D)) * 0.25, 2) # gives numbers spread about −1 to 1. Times 0.25, they spread about −0.25 to 0.25:
print("\nLearned P starts random, training shapes it:")
print(P_learned)

# Add position to token (E is the same table as step 2): same digit, different place -> different vector
rngE = np.random.default_rng(0)
E = np.round(rngE.normal(0, 1, (V, D)), 2)
tokens = np.array([4, 7, 4, 9])
x = E[tokens] + P[:4]
print("\nx = E[tokens] + P   for tokens", tokens)
print(x)
print("Row 0 and row 2 are both digit 4, but now they differ (they know their position).")
