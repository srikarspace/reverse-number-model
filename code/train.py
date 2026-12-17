"""
train.py — Step 14: train the model.  forward -> loss -> backward -> nudge, over and over.

    uv run train.py

To experiment (Phase 16), change the SETTINGS below and run again.
"""
import numpy as np
import model
import model_ffn

# ======================= SETTINGS (change these to experiment) =======================
STEPS = 600               # how many learning steps
LEARNING_RATE = 0.5       # how hard to tug the leash
BATCH_SIZE = 32           # examples per step
POSITIONS = "learned"     # "learned", "sin" or "none"
USE_FFN = False           # True = add the feed-forward block (Phase 17)
SEED = 0                  # which random start
SAVE_TO = "weights.npz"   # the brain file
# =====================================================================================

if USE_FFN:
    M = model_ffn         # M is "the model we're using"
else:
    M = model


def sin_cos_positions():
    """Seat badges from sin and cos (Phase 4, option A)."""
    P = np.zeros((M.T, M.D))
    for pos in range(M.T):
        for i in range(0, M.D, 2):
            angle = pos / (10000 ** (i / M.D))
            P[pos, i] = np.sin(angle)
            P[pos, i + 1] = np.cos(angle)
    return P


def accuracy(params, test_x):
    """% of single digits right, and % of whole 8-digit numbers right."""
    digits_right = 0
    numbers_right = 0
    for n in range(len(test_x)):
        guess = M.predict(params, test_x[n])
        correct = test_x[n][::-1]
        right = np.sum(guess == correct)
        digits_right = digits_right + right
        if right == M.T:
            numbers_right = numbers_right + 1
    return digits_right / (len(test_x) * M.T), numbers_right / len(test_x)


# ---- set up the knobs ----
params = M.init_params(SEED)
frozen = []                               # knobs we do NOT train
if POSITIONS == "sin":
    params["P"] = sin_cos_positions()
    frozen.append("P")
if POSITIONS == "none":
    params["P"] = np.zeros((M.T, M.D))    # all-zero badges = no position info
    frozen.append("P")

rng = np.random.default_rng(SEED + 100)
test_x = rng.integers(0, 10, (1000, M.T))   # a fixed exam the model never practices on

print("parameters:", M.count_params(params), "  lr:", LEARNING_RATE, "  batch:", BATCH_SIZE,
      "  positions:", POSITIONS, "  ffn:", USE_FFN)
print(" step    loss   digit-acc   sequence-acc")

for step in range(1, STEPS + 1):
    # 1. fresh homework
    x = rng.integers(0, 10, (BATCH_SIZE, M.T))
    y = x[:, ::-1]                         # every row reversed
    # 2 + 3. guess, loss, blame
    loss, grads = M.batch_loss_and_grads(params, x, y)
    # 4. nudge every knob a little bit downhill
    for name in params:
        if name not in frozen:
            params[name] = params[name] - LEARNING_RATE * grads[name]

    if step == 1 or step % 50 == 0:
        digit_acc, seq_acc = accuracy(params, test_x)
        print(f"{step:5d}  {loss:6.3f}   {digit_acc:8.1%}   {seq_acc:10.1%}")

M.save(params, SAVE_TO)
print("saved weights to", SAVE_TO)
