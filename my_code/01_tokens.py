import numpy as np

T = 8
rng = np.random.default_rng(0)

def to_text(numbers):
    txt = ""
    for d in numbers:
        txt += str(d)
    return txt

def make_batch(batch_size, rng):
    tokens = rng.integers(0, 10, (batch_size, T))
    targets = tokens[:, ::-1]
    return tokens, targets

tokens, targets = make_batch(4, rng)
print("tokens shape:", tokens.shape)

for n in range(len(tokens)):
    print("input:", to_text(tokens[n]), " -> target:", to_text(targets[n]))