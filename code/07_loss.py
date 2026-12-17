"""Step 7 — Cross-entropy loss: one number that says how wrong the model is."""
import numpy as np


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


# Model's probabilities for ONE output position (digits 0..9). The correct digit is 5.
target = 5
confident_right = np.array([.01, .01, .01, .01, .03, .90, .01, .01, .00, .01])
unsure          = np.full(10, 0.10)
confident_wrong = np.array([.01, .01, .01, .01, .90, .03, .01, .01, .00, .01])

for name, p in [("confident & right", confident_right), ("unsure (random)", unsure), ("confident & wrong", confident_wrong)]:
    print(f"{name:18s}  p[correct] = {p[target]:.2f}   loss = -ln(p) = {-np.log(p[target]):.3f}")

print("\nA random model guesses 1/10 for every digit -> loss = ln(10) =", round(np.log(10), 3))
print("That's why training logs start near 2.3.")

# From raw scores (logits) all the way to loss
logits = np.array([1.0, 2.0, 0.5])      # 3-class mini example
p = softmax(logits)
print("\nlogits", logits, "-> probs", np.round(p, 3), "-> loss if class 1 is right:", round(-np.log(p[1]), 3))
