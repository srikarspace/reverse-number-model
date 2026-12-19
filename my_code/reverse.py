import sys
import numpy as np
import model                         # YOUR model

params = model.load("weights.npz")   # the brain file YOUR train.py saved

if len(sys.argv) > 1:                # sys.argv = the words typed after "uv run reverse.py"
    digits = sys.argv[1]             # e.g. "47496358" (a string)
else:
    digits = "47496358"

tokens = []
for ch in digits:
    tokens.append(int(ch))
tokens = np.array(tokens)

logits, saved = model.forward(params, tokens)
probs = model.softmax_rows(logits)
guess = np.argmax(probs, axis=1)

print("input   :", digits)
print("model   :", model.to_text(guess))
if model.to_text(guess) == digits[::-1]:
    print("correct :", digits[::-1], " ✅")
else:
    print("correct :", digits[::-1], " ❌")

print("confidence per output position:")
for i in range(len(tokens)):
    print(f"  pos {i}: digit {guess[i]}  {probs[i, guess[i]]:6.1%}")