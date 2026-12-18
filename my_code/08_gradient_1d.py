import numpy as np

x = 2.0
target = 6.0

def train(learning_rate, steps=6):
    w = 0.0
    print("learning rate =", learning_rate)
    for step in range(steps):
        prediction = w * x
        loss = (prediction - target) ** 2
        gradient = 2 * (prediction - target) * x
        print(f"  step {step}: w={w:7.3f}  loss={loss:8.3f}  gradient={gradient:8.3f}")
        w = w - (learning_rate * gradient)

train(0.05)
train(0.01)
train(0.3)
