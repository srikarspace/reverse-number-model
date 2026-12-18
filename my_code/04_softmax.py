import numpy as np

a = np.array([1, 2])
b = np.array([3, 1])
c = np.array([-2, 1])

print("a.b =", a @ b, "  (1*3 + 2*1)")
print("a.c =", a @ c, "  (1*-2 + 2*1)  -> unrelated")

# without subtracting the max
def softmax(z):
    e = np.exp(z)
    return e / e.sum()

# with subtracting the max
def softmax_sub(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()

scores = np.array([2.0, 1.0, 0.1])
print("\nscores        :", scores)
print("exp(scores)   :", np.round(np.exp(scores), 3))
print("sum of exps   :", round(np.exp(scores).sum(), 3))
print("softmax       :", np.round(softmax(scores), 3), " sum =", softmax(scores).sum())

# Bigger gaps between scores -> more confident (sharper) softmax
for scale in [0.5, 1, 5]:
    print(f"softmax(scores * {scale}) =", np.round(softmax(scores * scale), 3))

# Subtracting the max is safe: softmax(z) == softmax(z - 100)
print("\nsoftmax([1002,1001,1000.1]) =", np.round(softmax_sub(np.array([1002, 1001, 1000.1])), 3))

def softmax_rows(m):
    max = []
    for i in range(len(m)):
        max.append(softmax_sub(m[i]))
    return max

print(np.round(softmax_rows(np.array([[2.0, 1.0, 0.1], [0.0, 0.0, 0.0]])), 3))

print(np.round(softmax_rows(np.array([[3.0, 0.0], [3.0, 0.0]])), 3))