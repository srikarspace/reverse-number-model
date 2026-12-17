"""Step 2 — Tokens and training data."""
import numpy as np

T = 8                                    # 8 digits per example
rng = np.random.default_rng(0)           # random number maker (seed 0 = same "random" numbers every run)


def to_text(digits):
    """[8, 5, 3] -> "853" """
    text = ""
    for d in digits:
        text = text + str(d)
    return text


def make_batch(batch_size, rng):
    tokens = rng.integers(0, 10, (batch_size, T))   # a grid of random digits: batch_size rows x 8 columns
    targets = tokens[:, ::-1]                        # every row, reversed
    return tokens, targets


tokens, targets = make_batch(4, rng)
print("tokens shape:", tokens.shape)
for n in range(len(tokens)):
    print("input:", to_text(tokens[n]), " -> target:", to_text(targets[n]))

# The rule the model must discover: output position i copies input position 7 - i
x = tokens[0]
y = targets[0]
for i in range(T):
    print(f"output pos {i} = {y[i]}  comes from input pos {T-1-i} = {x[T-1-i]}")

print("number of possible 8-digit inputs:", 10**T)
