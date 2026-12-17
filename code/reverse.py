"""Step 15 — Use the trained model:  uv run reverse.py 47496358"""
import sys
import numpy as np
import model

params = model.load("weights.npz")
if "W1" in params:          # the brain file has feed-forward knobs -> use the FFN model
    import model_ffn
    M = model_ffn
else:
    M = model

if len(sys.argv) > 1:       # sys.argv = the words you typed after "uv run reverse.py"
    digits = sys.argv[1]
else:
    digits = "47496358"

if len(digits) != M.T or not digits.isdigit():
    print("please give exactly", M.T, "digits")
    sys.exit()

tokens = []
for ch in digits:
    tokens.append(int(ch))   # "4" -> 4
tokens = np.array(tokens)

logits, saved = M.forward(params, tokens)
probs = M.softmax_rows(logits)
guess = np.argmax(probs, axis=1)

print("input   :", digits)
print("model   :", M.to_text(guess))
if M.to_text(guess) == digits[::-1]:
    print("correct :", digits[::-1], " ✅")
else:
    print("correct :", digits[::-1], " ❌")

print("\nconfidence per output position:")
for i in range(M.T):
    d = guess[i]
    print(f"  pos {i}: digit {d}  {probs[i, d]:6.1%}")
