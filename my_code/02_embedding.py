import numpy as np

V, D = 10, 4
rng = np.random.default_rng(0)
E = np.round(rng.normal(0, 1, (V, D)), 2)
print("Embedding table E (row d = vector for digit d):")
print(E)

digit = 3
one_hot = np.zeros(V)
one_hot[digit] = 1
print("\none-hot for 3:", one_hot)
print("one_hot @ E  :", one_hot @ E)
print("E[3]         :", E[digit])

tokens = np.array([4, 7, 4, 9])
print(f"\nembed a sequence {tokens} ->  E[{tokens}] \n {E[tokens]}")
print("\nembed a sequence", tokens, "->  shape", E[tokens].shape)