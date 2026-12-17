"""Phase 1b — The Python + NumPy you need for this course (beyond the basics).

You already know variables, strings, for loops, if, lists, functions and dictionaries.
This file shows the few NEW things the course uses. Run it and read each output next to its code.
"""
import numpy as np        # (1) borrow the numpy library and call it "np" for short

print("=== 2. numpy arrays: like lists, but you can do math on the whole thing ===")
a = np.array([1, 2, 3])
b = np.array([10, 20, 30])
print("a + b     =", a + b)          # adds matching items
print("a * 2     =", a * 2)          # doubles every item
print("a * b     =", a * b)          # multiplies matching items
print("np.sum(a) =", np.sum(a))

print("\n=== 3. grids (2-D arrays): rows and columns ===")
grid = np.array([[1, 2, 3],
                 [4, 5, 6]])
print("grid.shape  =", grid.shape)   # (rows, columns)
print("grid[0]     =", grid[0])      # row 0
print("grid[1, 2]  =", grid[1, 2])   # row 1, column 2
print("grid[:, 0]  =", grid[:, 0])   # ":" means "every row" -> column 0

print("\n=== 4. reversing with [::-1] ===")
print("[1,2,3][::-1]  =", [1, 2, 3][::-1])
print("grid[:, ::-1]  =\n", grid[:, ::-1])   # every row, reversed

print("\n=== 5. making arrays ===")
z = np.zeros((2, 3))                  # a 2 x 3 grid of zeros
print("np.zeros((2, 3)) =\n", z)
c = a.copy()                          # a separate copy (changing c won't change a)
c[0] = 99
print("a =", a, "  c =", c)

print("\n=== 6. picking rows with a list of row numbers ===")
table = np.array([[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]])
print("table[[4, 1, 4]] =\n", table[[4, 1, 4]])   # rows 4, 1, 4 -> this is how E[tokens] works

print("\n=== 7. math helpers ===")
s = np.array([2.0, 1.0, 0.1])
print("np.exp(s)    =", np.exp(s))
print("np.log(1.0)  =", np.log(1.0))
print("np.sqrt(16)  =", np.sqrt(16))
print("np.max(s)    =", np.max(s))
print("np.argmax(s) =", np.argmax(s), " (the POSITION of the biggest number)")

print("\n=== 8. axis=1: do it for each row ===")
print("np.sum(grid, axis=1)    =", np.sum(grid, axis=1))      # [1+2+3, 4+5+6]
print("np.argmax(grid, axis=1) =", np.argmax(grid, axis=1))   # biggest position in each row

print("\n=== 9. matrix multiply @ and transpose .T ===")
v = np.array([2, 1, 3])
W = np.array([[1, 0],
              [2, -1],
              [0, 1]])
print("v @ W =", v @ W)               # the converter example from Phase 1
print("grid.T =\n", grid.T)           # rows become columns

print("\n=== 10. random numbers ===")
rng = np.random.default_rng(0)        # seed 0 -> the same "random" numbers every run
print("rng.integers(0, 10, 5)      =", rng.integers(0, 10, 5))        # 5 random digits 0..9
print("rng.integers(0, 10, (2, 4)) =\n", rng.integers(0, 10, (2, 4)))
print("rng.normal(0, 1, 3)         =", rng.normal(0, 1, 3))           # 3 random decimals around 0


print("\n=== 11. a function can return TWO things ===")
def smallest_and_biggest(numbers):
    return np.min(numbers), np.max(numbers)


low, high = smallest_and_biggest(np.array([5, 2, 9]))
print("low =", low, " high =", high)

print("\n=== 12. f-strings with number formats ===")
x = 3.14159
print(f"{x:.2f}")        # 2 decimals
print(f"{0.987:.1%}")    # as a percentage with 1 decimal
print(f"[{7:5d}]")       # whole number, 5 characters wide
