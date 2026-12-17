"""Step 2 — One-hot vectors and the token embedding table."""
import numpy as np

V, D = 10, 4                     # 10 digits, each becomes 4 numbers (small so you can read it)
rng = np.random.default_rng(0)
E = np.round(rng.normal(0, 1, (V, D)), 2)   # random table, rounded so it's easy to read
print("Embedding table E (row d = vector for digit d):")
print(E)

digit = 3
one_hot = np.zeros(V)
one_hot[digit] = 1
print("\none-hot for 3:", one_hot)
print("one_hot @ E  :", one_hot @ E)       # matrix multiply...
print("E[3]         :", E[digit])          # ...is just picking row 3

tokens = np.array([4, 7, 4, 9])
print("\nembed a sequence", tokens, "->  shape", E[tokens].shape)
print(E[tokens])
print("\nNotice: both 4s get the SAME vector. The embedding alone has no idea WHERE a digit is.")
