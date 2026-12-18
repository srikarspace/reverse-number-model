import numpy as np

def loss_for_one_seat(probs, correct_digit):
    return - np.log(probs[correct_digit])

right = np.array([.01, .01, .01, .01, .03, .90, .01, .01, .00, .01])
unsure = np.zeros(10) + 0.10            # ten 10%s
wrong = np.array([.01, .01, .01, .01, .90, .03, .01, .01, .00, .01])

print(f"{loss_for_one_seat(right, 5):.3f}")     # should be 0.105
print(f"{loss_for_one_seat(unsure, 5):.3f}")    # should be 2.303
print(f"{loss_for_one_seat(wrong, 5):.3f}")     # should be 3.507