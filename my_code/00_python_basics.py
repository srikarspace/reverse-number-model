import numpy as np

# array
print("=== 1. numpy ===")
print("=== 2. arrays: like lists, but you can do math on the whole thing ===")
a = np.array([1,2,3])
b = np.array([4,5,6])

print(a)
print(b)
print("a + b = ", a + b)
print("a * 2 = ", a * 2)
print("a * b = ", a * b)
print("np.sum(a) = ", np.sum(a))

# grid
print("\n=== 3. grids (2-D arrays): rows and columns ===")
grid = np.array([[1,2,3],
                 [4,5,6]])
print(grid)
print(f"grid.shape   = {grid.shape}")
print(f"grid[0]      = {grid[0]}")
print(f"grid[1,2]    = {grid[1,2]}")
print(f"grid[:,2]    = {grid[:,2]}")

# reverse
print("\n=== 4. reversing with [::-1] ===")
print(f"[1,2,3][::-1]  = {[1,2,3][::-1]}")
print(f"grid[:, ::-1] = \n {grid[:, ::-1]}")

print("\n=== 5. making arrays ===")
z = np.zeros((2,3))
print("np.zeros((2, 3)) =\n", z)
c = a.copy()
c[0] = 99
print("a =", a, "  c =", c)

print("\n=== 6. picking rows with a list of row numbers ===")
table = np.array([[0,0], [1,1], [2,2], [3,3], [4,4]])
print("table = \n", table)
print(f"table.shape   = {table.shape}")
print("table[[4, 1, 3]] =\n", table[[4, 1, 3]])

print("\n=== 7. math helpers ===")
s = np.array([2.0, 1.0, 0.1])
print(f"s = {s}")
print("np.exp(s)    =", np.exp(s))
print("np.log(1.0)  =", np.log(1.0))
print("np.sqrt(16)  =", np.sqrt(16))
print("np.max(s)    =", np.max(s))
print("np.argmax(s) =", np.argmax(s), " (the POSITION of the biggest number)")

print("\n=== 8. axis=1: do it for each row ===")
print("np.sum(grid, axis=1)    =", np.sum(grid, axis=1))
print("np.argmax(grid, axis=1) =", np.argmax(grid, axis=1))

print("\n=== 9. matrix multiply @ and transpose .T ===")
v = np.array([2, 1, 3])
W = np.array([[1, 0],
              [2, -1],
              [0, 1]])
print("v @ W = ", v @ W )
print("grid.T = \n", grid.T)

print("\n=== 10. random numbers ===")
rng = np.random.default_rng(0)
print("array rng.integers(0,9,5) = ", rng.integers(0,9,8))
print("grid rng.integers(0,9,(5,4)) = \n ", rng.integers(0,9,(5,4)))
print("rng.normal(0, 1, 4)         =", rng.normal(0, 1, 4)) 

print("\n=== 11. a function can return TWO things ===")
def smallest_and_biggest(numbers):
    return np.min(numbers), np.max(numbers)

arr = np.array([5, 2, 9])
low, high = smallest_and_biggest(arr)
print("array =", arr)
print("low =", low, " high =", high)

print("\n=== 12. f-strings with number formats ===")
x = 0.14159
print(f"x = {x}")
print(f"{x:0.2f}")
print(f"{x:.1%}")
print(f"[{7:5d}]")

print("\n=== 13. test ===")
x = np.array([1, 2, 3])
y = np.array([1, 0, -1])
print(f"x = {x}")
print(f"y = {y}")
print(f"x @ y = {x @ y}")

grid53 = np.zeros((5,3))
grid37 = np.zeros((3,7))
gird_53_37 = grid53 @ grid37
print(f"grid(5,3) @ grid(3,7) size is = {gird_53_37.shape}")

