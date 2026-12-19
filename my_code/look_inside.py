"""Step 15 — Look inside: which input seat does each output seat look at?"""
import numpy as np
import model

params = model.load("weights.npz")
if "W1" in params:          # feed-forward knobs -> use the FFN model
    import model_ffn
    M = model_ffn
else:
    M = model

tokens = np.array([4, 7, 4, 9, 6, 3, 5, 8])
logits, saved = M.forward(params, tokens)
a = saved["a"]                                   # the 8 x 8 attention percentages

print("attention weights (row = output position, column = input position):\n")
header = "        "
for j in range(M.T):
    header = header + f"in{j}  "
print(header)
for i in range(M.T):
    row = f"out{i}   "
    for j in range(M.T):
        if a[i, j] >= 0.005:
            row = row + f"{a[i, j]:.2f} "
        else:
            row = row + "  .  "
    print(row + f"   -> looks at in{np.argmax(a[i])}")

print("\nas a picture (█ = strong attention):\n")
shades = " ░▒▓█"                                 # 5 shades: empty ... full
for i in range(M.T):
    line = "  "
    for j in range(M.T):
        level = min(4, int(a[i, j] * 5))          # 0..4
        line = line + shades[level] * 2
    print(line)
print("\nThe bright anti-diagonal IS the reversal rule. Nobody wrote it — training found it.")
