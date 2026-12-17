"""Step 13 — Prove our hand-written backward pass in model.py is correct.

Idea (Phase 10): nudge one knob a teeny bit up and down, see how much the loss changes,
and compare with the gradient our formulas computed.
"""
import numpy as np
import model as M

rng = np.random.default_rng(1)
params = M.init_params(seed=0)
tokens = rng.integers(0, 10, (4, M.T))     # 4 random examples
targets = tokens[:, ::-1]                  # reversed

print("total parameters:", M.count_params(params))
for name in params:
    arr = params[name]
    print(f"  {name:2s} {arr.shape[0]:2d} x {arr.shape[1]:2d} = {arr.size}")

loss, grads = M.batch_loss_and_grads(params, tokens, targets)
print(f"\nloss at random start: {loss:.4f}   (ln 10 = {np.log(10):.4f})\n")

eps = 1e-5
for name in params:
    arr = params[name]
    worst = 0
    for attempt in range(5):                       # check 5 random knobs in each grid
        i = rng.integers(0, arr.shape[0])          # random row
        j = rng.integers(0, arr.shape[1])          # random column
        old = arr[i, j]
        arr[i, j] = old + eps
        up, _ = M.batch_loss_and_grads(params, tokens, targets)
        arr[i, j] = old - eps
        down, _ = M.batch_loss_and_grads(params, tokens, targets)
        arr[i, j] = old                            # put it back
        numeric = (up - down) / (2 * eps)
        formula = grads[name][i, j]
        error = abs(numeric - formula) / (abs(numeric) + abs(formula) + 1e-12)
        if error > worst:
            worst = error
    if worst < 1e-4:
        verdict = "OK"
    else:
        verdict = "BUG!"
    print(f"{name:2s}  worst relative error = {worst:.1e}   {verdict}")
