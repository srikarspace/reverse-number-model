"""Step 8 — Gradient descent with ONE weight. Do this on paper first!

Model:  prediction = w * x          Loss: (prediction - target)^2
Data :  x = 2, target = 6           (so the perfect w is 3)
Gradient (slope of loss w.r.t. w):  dL/dw = 2 * (w*x - target) * x
Update:  w = w - lr * dL/dw
"""
x, target = 2.0, 6.0


def train(lr, steps=6, w=0.0):
    print(f"\nlearning rate = {lr}")
    for step in range(steps):
        pred = w * x
        loss = (pred - target) ** 2
        grad = 2 * (pred - target) * x
        print(f"  step {step}: w={w:7.3f}  pred={pred:7.3f}  loss={loss:8.3f}  grad={grad:8.3f}")
        w = w - lr * grad
    return w


train(0.05)          # good: walks steadily to 3
train(0.01)          # too small: crawls ("still waiting next Tuesday")
train(0.3)           # too big: overshoots and blows up ("dog spins in circles")

# Checking a gradient numerically: nudge w a tiny bit and watch the loss change
def loss(w):
    return (w * x - target) ** 2


w = 1.0
eps = 0.00001
print("\nformula gradient at w=1:", 2 * (w * x - target) * x)
print("numeric gradient at w=1:", (loss(w + eps) - loss(w - eps)) / (2 * eps))
