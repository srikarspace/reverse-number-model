import numpy as np
import model

STEPS = 600
LEARNING_RATE = 0.5
BATCH_SIZE = 32
POSITIONS = "learned"

def sin_cos_positions():
    T = model.T
    D = model.D
    P = np.zeros((T,D))
    for pos in range(T):
        for i in range(0, D, 2):
            angle = pos / (10000 ** (i / D))
            P[pos, i] = np.sin(angle)
            P[pos, i + 1] = np.cos(angle)
    return P

def accuracy(params, test_x):
    """% of single digits right, and % of whole numbers right."""
    digits_right = 0
    numbers_right = 0
    for n in range(len(test_x)):
        guess = model.predict(params, test_x[n])
        correct = test_x[n][::-1]
        right = np.sum(guess == correct)        # how many of the 8 seats match
        digits_right = digits_right + right
        if right == 8:
            numbers_right = numbers_right + 1
    return digits_right / (len(test_x) * 8), numbers_right / len(test_x)


params = model.init_params(0)
if POSITIONS == "none":
    params["P"] = np.zeros((8, 16))
if POSITIONS == "sin":
    params["P"] = sin_cos_positions()

rng = np.random.default_rng(100)
test_x = rng.integers(0, 10, (1000, 8))         # the exam: made FIRST, never trained on

for step in range(1, STEPS + 1):
    x = rng.integers(0, 10, (BATCH_SIZE, 8))
    y = x[:, ::-1]                              # every row reversed
    loss, grads = model.batch_loss_and_grads(params, x, y)
    for name in params:
        if name == "P" and POSITIONS == "none":
            continue
        params[name] = params[name] - LEARNING_RATE * grads[name] # nudge param knobs

    if step == 1 or step % 50 == 0:
        digit_acc, seq_acc = accuracy(params, test_x)
        print(f"{step:5d}  {loss:6.3f}   {digit_acc:8.1%}   {seq_acc:10.1%}")

model.save(params, "weights.npz")
print("saved weights to weights.npz")