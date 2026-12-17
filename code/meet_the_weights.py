"""Meet the 6 knob grids: E, P, Wq, Wk, Wv, Wo — before and after training.

    uv run meet_the_weights.py          (run train.py first so weights.npz exists)
"""
import numpy as np
import model as M

np.set_printoptions(precision=1, suppress=True, linewidth=120)   # print 1 decimal, no 1e-05 style
before = M.init_params(seed=0)                  # the random numbers training started from
after = M.load("weights.npz")                   # the numbers after training

jobs = {
    "E":  "token embedding: row d = 16-number description of digit d",
    "P":  "position embedding: row i = 16-number description of position i",
    "Wq": "query maker: turns my 16 numbers into 'what I'm looking for'",
    "Wk": "key maker: turns my 16 numbers into 'what I am / my label'",
    "Wv": "value maker: turns my 16 numbers into 'what I hand over'",
    "Wo": "output reader: turns 16 numbers into 10 scores (one per digit)",
}

print("=== 1. The six matrices (the 1216 knobs) ===")
for name in after:
    grid = after[name]
    print(f"{name:2s} {grid.shape[0]:2d} x {grid.shape[1]:2d} = {grid.size:3d}   {jobs[name]}")
print("total =", M.count_params(after))

print("\nE[4] (the 16 numbers that mean 'digit 4') after training:")
print(after["E"][4])
print("P[0] (the 16 numbers that mean 'position 0') after training:")
print(after["P"][0])


def position_match(p):
    """How much does seat i's QUESTION match seat j's NAME TAG?  (P Wq)(P Wk)^T / sqrt(D)"""
    questions = p["P"] @ p["Wq"]
    name_tags = p["P"] @ p["Wk"]
    return questions @ name_tags.T / np.sqrt(M.D)


def digit_match(p):
    """Same, but for digits instead of seats:  (E Wq)(E Wk)^T / sqrt(D)"""
    questions = p["E"] @ p["Wq"]
    name_tags = p["E"] @ p["Wk"]
    return questions @ name_tags.T / np.sqrt(M.D)


def copy_table(p):
    """If attention grabs digit d's package, which output digit does it vote for?  E Wv Wo"""
    return p["E"] @ p["Wv"] @ p["Wo"]


print("\n=== 2. P + Wq + Wk together: 'which position should I look at?' ===")
m = position_match(before)
print("\nBEFORE training  (row = asking position, column = position being looked at)")
print(m)
print("   biggest in each row ->", np.argmax(m, axis=1))
m = position_match(after)
print("\nAFTER training")
print(m)
print("   biggest in each row ->", np.argmax(m, axis=1))
print("   reversal needs       ->", np.array([7, 6, 5, 4, 3, 2, 1, 0]))

print("\n=== 3. E + Wq + Wk together: does the DIGIT itself matter for where to look? ===")
d = digit_match(after)
p = position_match(after)
print(f"after training, digit-vs-digit scores range only {np.min(d):.1f} .. {np.max(d):.1f}  (small = digits barely matter)")
print(f"compare: position-vs-position scores range {np.min(p):.1f} .. {np.max(p):.1f}")

print("\n=== 4. E + Wv + Wo together: 'I grabbed digit d — what do I output?' ===")
m = copy_table(before)
print("\nBEFORE training  (row = digit grabbed, column = score for output digit)")
print(m)
print("   biggest in each row ->", np.argmax(m, axis=1))
m = copy_table(after)
print("\nAFTER training")
print(m)
print("   biggest in each row ->", np.argmax(m, axis=1))
print("   copying needs        ->", np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]))
