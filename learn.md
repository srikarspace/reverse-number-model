# Learn: Build an AI That Reverses Numbers

> You type `47496358`. The AI answers `85369474`.
>
> In this course you build that AI **yourself**, from nothing, in Python. It's a real **transformer**, the
> same kind of brain that powers ChatGPT, just tiny. You'll see every single multiplication. You'll even do
> some of them with pen and paper.
>
> Based on the video *"Training a transformer on a 1979 PDP-11"* (Dave's Garage,
> https://www.youtube.com/watch?v=OUE3FSIk46g). In the video, a computer older than your parents trains
> this exact model, called **Attention 11**. If a 1979 computer can do it, your laptop can too.

---

## Before you start: why this book exists

Most people use AI. Very few know what's actually going on inside. This book is your **foundation**: the first
model you build completely by hand. Every model you build after this, whether it sorts numbers, writes names,
recognizes images or chats, will reuse the same ideas you learn here: **tokens, embeddings, attention, loss,
gradients, training**. The tiny reversing model is just a safe place to learn them with nothing hidden.

By the last page you will be able to:
- explain how a transformer works, one step at a time, to a friend
- do a full forward pass and a full learning step **with a pencil**
- write a transformer **from scratch** in Python, including the backward pass
- train it, test it, and read what it learned
- rewrite it in **PyTorch**, the library real AI labs use
- follow a **step-by-step recipe** to build your next model

## How to use this course

The course has **6 parts** and **22 small phases** (plus Phase 1b, a Python warm-up). Each phase teaches **one** new idea. Do them in order.
Every phase builds on the one before it. At the end of each part there's a short **Part review**. Do it a day
later. Remembering after a break is what makes it stick.

For each phase:
1. **Read** the explanation.
2. ✏️ **Do the paper part.** A calculator is fine.
3. **Run the finished code** in `code/` and compare it with the "Expected output" box. Every output in this doc
   came from the real code.
4. 🛠 **Your turn: write it.** Each phase has a block where *you* write the code in your own folder,
   `my_code/`. You get a starter with `# TODO` blanks to fill in, plus the output you should see. Type it, don't
   copy-paste. Typing it is how you learn it. Stuck? The full answer is the matching file in `code/`.
5. Read the **✅ You now know** line at the end. If it doesn't make sense, re-read the phase.

By the end, `my_code/` holds **your own complete transformer**: model, training, and a reverse tool.

```bash
mkdir my_code          # once, inside reverse-number-model/
cd my_code
uv run 01_tokens.py    # run your own files the same way
```

**Math you need:** adding, multiplying, and a bit of trigonometry (sin, cos). Anything else is explained
when it first shows up.

**Python you need:** the basics: variables, strings, `for` loops, `if`, lists, functions and dictionaries
(like the [futurecoder](https://futurecoder.io/course/#toc) course). The code is written in **simple Python**
on purpose: plain loops, one example at a time, no tricks. The few new things (NumPy grids, `@`, `[::-1]`, …)
are taught in **Phase 1b**.

### Setup (once)

We use a tool called [uv](https://docs.astral.sh/uv/) to run Python. It installs **numpy**, a library
that does math on lists and grids of numbers, and that's the only library we use.

```bash
cd reverse-number-model
uv sync                 # sets everything up (already done for you)
cd code
uv run 01_tokens.py     # run any file like this
```

### Course map

| Part | Phase | You learn | File |
|---|---|---|---|
| **1. The idea** | 0 | What we're building and how an AI "learns" | — |
| **2. Warm-up** | 1 | Vectors, dot product, matrix multiply (on paper) | — |
| | 1b | The Python + NumPy toolkit (and coding Phase 1) | `00_python_basics.py` |
| **3. Build the machine** | 2 | Tokens: digits as data | `01_tokens.py` |
| | 3 | Embeddings: the **E** table | `02_embedding.py` |
| | 4 | Positions: the **P** table | `03_positions.py` |
| | 5 | Softmax: scores → percentages | `04_softmax.py` |
| | 6 | Attention: **Wq, Wk, Wv** | `05_attention.py` |
| | 7 | Finishing the machine: residual + **Wo** | — |
| | 8 | Build a reverser **by hand** | `06_hand_wired.py` |
| **4. Teach the machine** | 9 | Loss: measuring "how wrong" | `07_loss.py` |
| | 10 | Gradient descent: learning with 1 knob | `08_gradient_1d.py` |
| | 11 | Backpropagation: who's to blame? | `09_backprop_basics.py` |
| | 12 | ✏️ One full learning step on paper | `paper_check.py` |
| | 13 | The full model in code | `model.py`, `10_gradcheck.py` |
| | 14 | Training! | `train.py` |
| **5. Explore** | 15 | Use it + look inside its brain | `reverse.py`, `look_inside.py`, `meet_the_weights.py` |
| | 16 | Experiments: break it on purpose | `train.py` (change its SETTINGS) |
| | 17 | The feed-forward block | `model_ffn.py` |
| | 18 | From here to ChatGPT | — |
| **6. Builder's playbook** | 19 | The recipe for building ANY model | — |
| | 20 | Debugging: when training goes wrong | — |
| | 21 | The same model in PyTorch | `torch_version.py` |
| | 22 | What carries over + your next projects | — |
| | | Cheat sheet + word list | end of doc |

---

# PART 1: THE IDEA

## Phase 0: What are we building?

### The task

Take 8 digits and flip them around:
```
input :  4 7 4 9 6 3 5 8
output:  8 5 3 6 9 4 7 4
```

That sounds too easy to need AI, and it is. We could write `digits[::-1]` in Python. But we **won't** tell
the AI the rule. We only show it examples, and it has to **figure the rule out by itself**. That's what makes it
"learning".

Why this task is perfect: reversing doesn't care **what** the digits are, only **where** they are.
```
output seat 0  gets the digit from  input seat 7
output seat 1  gets the digit from  input seat 6
...
output seat 7  gets the digit from  input seat 0
```
So the AI must learn to **move information from one place to another based on position**. That skill,
"look over there and grab what you need", is called **attention**. It's the heart of every transformer.
The video calls this little task "a microscope slide" of how transformers work.

### How does an AI learn? (the dog-training idea)

The video's favorite comparison: training an AI is like **training a dog**.

1. Show it an example.
2. Let it **guess**.
3. Tell it **how wrong** it was.
4. Gently tug the leash in the right direction.
5. Repeat thousands of times.

Tug **too hard** and the dog panics and spins in circles. Tug **too softly** and you'll still be waiting next
Tuesday. (In AI, how hard you tug is called the **learning rate**. You'll play with it in Phase 16.)

Inside the computer, the "dog" is just **1216 numbers**. Each number is like a **knob**. At the start all the
knobs are set randomly, so the AI guesses randomly. Learning = turning each knob a tiny bit, over and over, until
the guesses come out right. **That's all AI training is.** No magic, just lots of small adjustments.

### The machine we'll build

Data flows from top to bottom, like a factory line:

```
 input digits      4    7    4    9    6    3    5    8
                   │
 ① look up each digit          (table E)    "what digit am I?"
 ② add its seat number          (table P)    "where am I sitting?"
                   │
 ③ ATTENTION: every seat looks at the other seats and grabs what it needs
               (knob grids Wq, Wk, Wv)
                   │
 ④ keep your own notes + add what you grabbed    (the "residual")
                   │
 ⑤ turn it into a score for each digit 0–9       (knob grid Wo)
                   │
 ⑥ pick the digit with the highest score
                   │
 output            8    5    3    6    9    4    7    4
```

### Meet the cast: the 6 grids of knobs

The model is made of 6 grids of numbers. Here they are **briefly**. Each one gets its own phase later,
so it's fine if they don't fully make sense yet.

| Name | Size | Its job, in one line | Learned in |
|---|---|---|---|
| **E** | 10 × 16 | a **dictionary**: one row for each digit 0–9 | Phase 3 |
| **P** | 8 × 16 | **seat badges**: one row for each seat 0–7 | Phase 4 |
| **Wq** | 16 × 16 | makes each seat's **question**: "who am I looking for?" | Phase 6 |
| **Wk** | 16 × 16 | makes each seat's **name tag**: "this is who I am" | Phase 6 |
| **Wv** | 16 × 16 | makes each seat's **package**: "this is what I'll hand over" | Phase 6 |
| **Wo** | 16 × 10 | **translator**: turns everything into 10 scores, one per digit | Phase 7 |

#### How to read the sizes (like "16 × 16" and "16 × 10")

A size is always **rows × columns**. But there are two kinds of grid, and the numbers mean different things in each.

**Lookup tables (E, P): rows = how many things, columns = 16 numbers each**
```
E  10 × 16    10 rows: one per digit (0–9)     16 columns: the 16 numbers describing that digit
P   8 × 16     8 rows: one per seat (0–7)      16 columns: the 16 numbers describing that seat
```

**Converters (Wq, Wk, Wv, Wo): rows = numbers IN, columns = numbers OUT**
```
Wq  16 × 16   16 in: a seat's 16-number description    16 out: that seat's 16-number question
Wk  16 × 16   16 in: a seat's 16-number description    16 out: that seat's 16-number name tag
Wv  16 × 16   16 in: a seat's 16-number description    16 out: that seat's 16-number package
Wo  16 × 10   16 in: a seat's 16 numbers after attention   10 out: one score per digit 0–9
```

Picture `Wo` like this:
```
                 score   score   score         score
                 for 0   for 1   for 2   ...   for 9      ← 10 columns = 10 outputs
 input number 1 [  .       .       .             .  ]
 input number 2 [  .       .       .             .  ]
   ...                                                    ← 16 rows = 16 inputs
 input number 16[  .       .       .             .  ]
```
Each **column** is a recipe for one output. "Score for digit 3" = (input 1 × knob) + (input 2 × knob) + … +
(input 16 × knob), using the 16 knobs in column 3. So 10 recipes × 16 knobs each = **160 knobs**.
`Wq` works the same way: 16 recipes (one per question number) × 16 knobs each = **256 knobs**.

**Why do the outputs have those sizes?**
- `Wo` outputs **10** because there are 10 possible answers (digits 0–9).
- `Wv` outputs **16** because its package gets **added** back onto the seat's 16 numbers (Phase 7), and you can only
  add vectors of the same length.
- `Wq` and `Wk` output the **same** size as each other because questions get dot-producted with name tags
  (Phase 6), and a dot product needs equal lengths. The designers picked 16 to keep it simple.
- The inputs are always **16** because every seat is described by 16 numbers (d_model = 16).

You'll practice this properly in Phase 1. For now: **lookup = rows are things. Converter = rows in, columns out.**

Count the knobs: `160 + 128 + 256 + 256 + 256 + 160 = 1216`. Every single thing the AI "knows" lives in these
1216 numbers.

Model settings (from the video):

| Setting | Value | Plain meaning |
|---|---|---|
| sequence length | 8 | 8 digits in, 8 out |
| vocabulary | 10 | 10 possible symbols: 0–9 |
| d_model | 16 | each digit is described by 16 numbers |
| layers / heads | 1 / 1 | just one attention step (big AIs stack ~100) |
| parameters | 1216 | the knobs |

✅ **You now know:** we're building a 1216-knob machine. It learns to reverse digits by guessing, checking, and
nudging its knobs over and over.

---

# PART 2: WARM-UP (MATH + PYTHON)

## Phase 1: Vectors, dot product, matrix multiply

AI math is mostly **one operation repeated millions of times**: multiply pairs of numbers and add them up.
Learn it here once and you've learned most of it.

### Vector = a list of numbers

```
[2, 1, 3]        a vector with 3 numbers
```
Think of a video-game character sheet: `[strength, speed, magic] = [2, 1, 3]`. A vector describes something
using several numbers.

### Matrix = a grid of numbers

```
[[1,  0],
 [2, -1],        3 rows × 2 columns  ("a 3×2 matrix")
 [0,  1]]
```

### Dot product = multiply matching pairs, then add

```
[1, 2] · [3, 1]  = 1·3 + 2·1    = 5     big   → the two vectors "agree"
[1, 2] · [-2, 1] = 1·(−2) + 2·1 = 0     zero  → they have nothing in common
```
**The dot product measures how similar two vectors are.** Attention (Phase 6) uses it to answer "does what
you have match what I'm looking for?"

### Matrix multiply = lots of dot products at once

A vector times a matrix: dot the vector with **each column** of the matrix.

✏️ Do this one:
```
              W = [[1,  0],        output[0] = [2,1,3]·column0 = 2·1 + 1·2 + 3·0    = 4
                   [2, -1],        output[1] = [2,1,3]·column1 = 2·0 + 1·(−1) + 3·1 = 2
                   [0,  1]]
[2, 1, 3] @ W = [4, 2]             3 numbers in → 2 numbers out
```
In Python, `@` means matrix multiply.

So a matrix works like a **converter machine**: a vector goes in and a new vector comes out. Each column is
a **recipe** for one output number: "take this much of input 0, this much of input 1…"

### The shape rule

```
(a × b) @ (b × c)  =  (a × c)        the two middle numbers must match
```
Example from our model: `(8 × 16) @ (16 × 16) = (8 × 16)`: 8 seats go in, 8 seats come out, each still 16 numbers.

### Transpose = flip rows and columns

```
A = [[1, 2, 3],        Aᵀ = [[1, 4],
     [4, 5, 6]]              [2, 5],
                             [3, 6]]       (2×3 becomes 3×2)
```
You'll see `Kᵀ` in attention. It just means "K, flipped".

✏️ **Exercise 1a.** `[1, 0, 2] @ [[1,1],[3,0],[0,2]]` = ?
<details><summary>answer</summary>column 0: 1·1 + 0·3 + 2·0 = 1. column 1: 1·1 + 0·0 + 2·2 = 5. Answer [1, 5].</details>

✏️ **Exercise 1b.** What shape is `(10 × 16) @ (16 × 10)`? And can you do `(8 × 16) @ (10 × 16)`?
<details><summary>answer</summary>10 × 10. No: the middle numbers (16 and 10) don't match.</details>

✅ **You now know:** dot product = similarity. Matrix = converter. Shapes must line up in the middle.
(You'll write the code for these yourself at the end of Phase 1b.)

---

## Phase 1b: The Python + NumPy toolkit

You know basic Python. This course uses a library called **NumPy** (Numerical Python), which gives you
lists and grids you can do math on. Here are the **only** new things you need, all in one file:
`code/00_python_basics.py`. Run it and read each output next to its code.

```bash
cd code
uv run 00_python_basics.py
```

| # | New thing | Example | Output | Used for |
|---|---|---|---|---|
| 1 | borrow a library | `import numpy as np` | — | everything |
| 2 | NumPy array: math on the whole list | `np.array([1,2,3]) * 2` | `[2 4 6]` | all the math |
| 3 | grid (2-D array) | `grid = np.array([[1,2,3],[4,5,6]])` | `grid.shape` → `(2, 3)` | knob grids |
| | one number | `grid[1, 2]` | `6` (row 1, column 2) | |
| | one row | `grid[0]` | `[1 2 3]` | |
| | one column | `grid[:, 0]` (`:` = every row) | `[1 4]` | |
| 4 | reversed | `[1,2,3][::-1]` | `[3, 2, 1]` | making targets |
| | every row reversed | `grid[:, ::-1]` | `[[3 2 1] [6 5 4]]` | |
| | first few rows | `grid[:1]` (rows before 1) | `[[1 2 3]]` | |
| 5 | grid of zeros | `np.zeros((2, 3))` | a 2×3 grid of 0s | blame grids |
| | a separate copy | `c = a.copy()` | changing `c` won't change `a` | |
| 6 | pick rows by number | `table[[4, 1, 4]]` | rows 4, 1, 4 | `E[tokens]` |
| 7 | math helpers | `np.exp`, `np.log`, `np.sqrt`, `np.sum`, `np.max` | | softmax, loss |
| | position of the biggest | `np.argmax([2.0, 1.0, 0.1])` | `0` | picking the answer |
| 8 | do it **for each row** | `np.sum(grid, axis=1)` | `[ 6 15]` | per-seat answers |
| 9 | matrix multiply | `v @ W` | the Phase 1 converter | everywhere |
| | transpose (flip) | `grid.T` | 3×2 grid | `k.T` in attention |
| 10 | random numbers | `rng = np.random.default_rng(0)` | same "random" every run (seed 0) | |
| | random whole numbers | `rng.integers(0, 10, 5)` | 5 digits from 0–9 | training data |
| | random decimals | `rng.normal(0, 1, 3)` | 3 numbers around 0 | starting knobs |
| 11 | return two things | `return low, high` → `low, high = f(...)` | | `forward` returns 2 things |
| 12 | number formats in f-strings | `f"{3.14159:.2f}"`, `f"{0.987:.1%}"`, `f"{7:5d}"` | `3.14`, `98.7%`, `    7` | printing results |

Two more you'll meet later:
- **`import model`** loads *your own* file `model.py`. Then you use its functions as `model.forward(...)`.
- **`if __name__ == "__main__":`**: the code under this line runs only when you run *that* file directly, not
  when another file imports it. Handy for tests at the bottom of a file.

### 🛠 Your turn: code Phase 1's math with plain loops

Create `my_code/01_math.py`. Write the dot product and matrix multiply **yourself with loops**, then check
them against NumPy's `@`.

```python
import numpy as np


def dot(a, b):
    total = 0
    for i in range(len(a)):
        total = total + 0      # TODO: replace 0 with "item i of a times item i of b"
    return total


def vector_times_matrix(v, W):
    rows = W.shape[0]
    cols = W.shape[1]
    out = np.zeros(cols)
    for j in range(cols):          # one output number per column (Phase 1: "each column is a recipe")
        out[j] = 0                 # TODO: dot of v with column j of W   (hint: column j is W[:, j])
    return out


print(dot(np.array([1, 2]), np.array([3, 1])))       # should print 5
W = np.array([[1, 0], [2, -1], [0, 1]])
v = np.array([2, 1, 3])
print(vector_times_matrix(v, W))                      # should print [4. 2.]
print(v @ W)                                          # NumPy's way: [4 2]
# TODO: try Exercise 1a with both your function and @
```
**You should see:** `5`, then `[4. 2.]`, then `[4 2]`. (`4.` just means 4 as a decimal number.)

✅ **You now know:** the NumPy tools the course uses, and you've written matrix multiply yourself.

### 🔁 Part 2 review (answer from memory, then check)
1. What does a dot product measure?
2. `[1, 2, 3] · [1, 0, −1]` = ?
3. A `(5 × 3)` matrix times a `(3 × 7)` matrix gives what shape?
4. In NumPy, what do `grid[2, 0]`, `grid[:, ::-1]` and `np.argmax(grid, axis=1)` give you?
<details><summary>answers</summary>1. How similar two vectors are. 2. 1 + 0 − 3 = −2. 3. 5 × 7. 4. The number in row 2, column 0. Every row reversed. The position of the biggest number in each row.</details>

---

# PART 3: BUILD THE MACHINE

In this part we build the machine and make it **guess** (that's called the **forward pass**). It won't be
smart yet. Teaching it comes in Part 4.

## Phase 2: Tokens (digits as data)

Computers handle symbols by giving each one an ID number, called a **token**. For us that's easy: the digit `7`
is token `7`. The full set of possible tokens is the **vocabulary**: `{0,1,2,…,9}`, so 10 tokens.

Getting training data is free, because we can make it up: pick 8 random digits, and the answer is the same
digits reversed. Unlimited homework, with the answer key included.

```python
# code/01_tokens.py
import numpy as np

T = 8                                     # 8 digits per example
rng = np.random.default_rng(0)            # random number maker (seed 0 = same "random" every run)

def make_batch(batch_size, rng):
    tokens = rng.integers(0, 10, (batch_size, T))   # a grid of random digits: batch_size rows x 8 columns
    targets = tokens[:, ::-1]                        # every row, reversed
    return tokens, targets
```

A **batch** is a pile of examples handled together, like grading a stack of tests at once. Shape `(4, 8)` means
4 examples of 8 digits each.

Expected output (`uv run 01_tokens.py`):
```
tokens shape: (4, 8)
input: 86523000  -> target: 00032568
input: 18695697  -> target: 79659681
...
output pos 0 = 0  comes from input pos 7 = 0
output pos 1 = 0  comes from input pos 6 = 0
...
number of possible 8-digit inputs: 100000000
```

There are **100 million** possible inputs, and training will only see about 20,000 of them. So the AI **can't
just memorize answers**. It has to learn the actual rule, like learning how multiplication works instead of
memorizing every answer.

✏️ **Exercise 2.** Write the target for `12345678`. Which input seat does output seat 2 copy from?
<details><summary>answer</summary>87654321. Output seat 2 copies input seat 7 − 2 = 5 (the digit 6).</details>

### 🛠 Your turn: `my_code/01_tokens.py`

```python
import numpy as np

T = 8
rng = np.random.default_rng(0)


def to_text(digits):
    """[8, 5, 3] -> "853" """
    text = ""
    for d in digits:
        text = text            # TODO: add str(d) onto the end of text
    return text


def make_batch(batch_size, rng):
    tokens = rng.integers(0, 10, (batch_size, T))
    targets = tokens           # TODO: every row reversed (Phase 1b, row 4 of the table)
    return tokens, targets


tokens, targets = make_batch(4, rng)
print("tokens shape:", tokens.shape)
# TODO: loop n over range(len(tokens)) and print
#       "input:", to_text(tokens[n]), " -> target:", to_text(targets[n])
```
**You should see** (seed 0 makes your "random" digits match):
```
tokens shape: (4, 8)
input: 86523000  -> target: 00032568
input: 18695697  -> target: 79659681
input: 65592860  -> target: 06829556
input: 38507781  -> target: 18770583
```
Keep `to_text`. You'll copy it into your model file later.

✅ **You now know:** digits are tokens, and we can make unlimited practice examples.

---

## Phase 3: Embeddings (the E table)

### The problem

A single number like `7` is too simple to work with. Is 7 "close to" 8? Should 9 be "bigger" than 1? For
reversing, those ideas don't even matter. We want the model to have **room to describe** each digit however it
finds useful.

### The fix: give each digit a 16-number "character sheet"

Each digit gets a **vector** of 16 numbers (D = 16). All 10 sheets are stacked in a table called **E**
(for "embedding"):

```
          16 columns ("traits")
        ┌──────────────────────┐
row 0   │ 16 numbers for "0"   │
row 1   │ 16 numbers for "1"   │
...     │         ...          │
row 9   │ 16 numbers for "9"   │
        └──────────────────────┘
E is 10 × 16 = 160 knobs
```

**What do the 16 traits mean?** Nobody decides! They start random, and training shapes them into whatever is
useful. It's like a character sheet where the game designer lets the game invent its own stats.

### Looking up a row = a matrix multiply

A **one-hot** vector is all zeros with a single 1, like a light switch panel with one switch on:
```
one-hot(3) = [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]          switch 3 is on
one-hot(3) @ E  =  0·row0 + 0·row1 + 0·row2 + 1·row3 + 0·...  =  row 3
```
So "look up row 3" and "multiply one-hot(3) by E" give the same answer. Code just does the fast version: `E[3]`.

```python
# code/02_embedding.py (core) — uses D = 4 so you can read it
E = np.round(rng.normal(0, 1, (V, D)), 2)     # random to start; training will shape it
one_hot = np.zeros(V); one_hot[3] = 1
print(one_hot @ E)                             # same as...
print(E[3])
print(E[np.array([4, 7, 4, 9])])               # look up a whole sequence at once
```

Expected output (part):
```
one_hot @ E  : [-2.33 -0.22 -1.25 -0.73]
E[3]         : [-2.33 -0.22 -1.25 -0.73]

embed a sequence [4 7 4 9] ->  shape (4, 4)
[[-0.54 -0.32  0.41  1.04]
 [-0.46  0.22 -1.01 -0.21]
 [-0.54 -0.32  0.41  1.04]      <- exactly the same as row 0!
 [-0.65 -0.13  0.78  1.49]]
```

### The new problem

Both `4`s get **exactly the same** vector. The model can't tell the 4 in seat 0 from the 4 in seat 2. For
reversing, where position is everything, that's a disaster. Next phase fixes it.

✏️ **Exercise 3.** Using the E table from the script, what is `[0,1,0,0,0,0,0,0,0,0] @ E`?
<details><summary>answer</summary>It switches on row 1: [-0.54, 0.36, 1.3, 0.95]</details>

### 🛠 Your turn: `my_code/02_embedding.py`

```python
import numpy as np

V = 10      # 10 digits
D = 4       # 4 numbers each (small, so you can read it)
rng = np.random.default_rng(0)
E = np.round(rng.normal(0, 1, (V, D)), 2)     # random table, rounded to 2 decimals
print(E)

one_hot = np.zeros(V)
# TODO: switch on position 3 of one_hot (set it to 1)
# TODO: print one_hot @ E   and   E[3]    -> they should be the same

tokens = np.array([4, 7, 4, 9])
# TODO: print E[tokens]  -> notice rows 0 and 2 are identical (both are digit 4)
```
**You should see:** both prints give `[-2.33 -0.22 -1.25 -0.73]`, and `E[tokens]` has two identical rows.

✅ **You now know:** **E** is a dictionary of 10 rows, one 16-number description per digit, and the model learns those descriptions.

---

## Phase 4: Positions (the P table)

### The fix: give every seat a badge

Make a second table, **P**, with one row per seat (8 rows × 16 numbers = 128 knobs). Then **add** the seat badge to
the digit's description:

```
x = E[digit] + P[seat]          "what I am" + "where I sit"
```
Now the 4 in seat 0 and the 4 in seat 2 have different vectors. ✅

Why **add** instead of putting them side by side? Adding keeps the vector at 16 numbers. Training learns to
spread the information out so both parts survive the mix, like two radio stations on different frequencies
sharing the same air.

### Option A: badges made from sin and cos (from the original 2017 transformer paper)

You already know trig, so here's a neat way to make badges without learning them:
```
P[pos, column i]   = sin( pos / 10000^(i/D) )
P[pos, column i+1] = cos( pos / 10000^(i/D) )
```
Think of **clock hands**. Columns 0–1 are a fast hand (the angle grows 1 radian per seat). Columns 2–3 are a slow
hand (the angle grows 0.01 radians per seat). The fast hand tells neighbors apart, and the slow hand tells far-away
seats apart. Every seat gets a unique "time".

Where 1 and 0.01 come from (D = 4, angles in **radians**):
```
columns 0-1: i = 0 → 10000^(0/4) = 1     → angle = pos / 1   = 0, 1,    2,    ... 7
columns 2-3: i = 2 → 10000^(2/4) = 100   → angle = pos / 100 = 0, 0.01, 0.02, ... 0.07
```
Tiny angles: sin(0.02) ≈ 0.02 and cos(0.02) ≈ 0.9998, so column 2 creeps up slowly and column 3 stays near 1.

Expected output (`uv run 03_positions.py`, D = 4):
```
[[ 0.     1.     0.     1.   ]     seat 0: sin(0), cos(0), sin(0), cos(0)
 [ 0.841  0.54   0.01   1.   ]     seat 1: sin(1), cos(1), sin(0.01), cos(0.01)
 [ 0.909 -0.416  0.02   1.   ]     seat 2
 [ 0.141 -0.99   0.03   1.   ]
 [-0.757 -0.654  0.04   0.999]
 [-0.959  0.284  0.05   0.999]
 [-0.279  0.96   0.06   0.998]
 [ 0.657  0.754  0.07   0.998]]
```

### Option B: learned badges (what the video's model uses, and what we use)

P starts as random numbers, and training shapes it, exactly like E. Simpler, and it works great when the
length is always 8.

```python
x = E[tokens] + P      # 8 seats × 16 numbers
```

Expected output, now the two 4s are different:
```
x = E[tokens] + P   for tokens [4 7 4 9]
[[-0.54   0.68   0.41   2.04 ]
 [ 0.381  0.76  -1.     0.79 ]
 [ 0.369 -0.736  0.43   2.04 ]     <- still digit 4, but no longer the same as row 0
 [-0.509 -1.12   0.81   2.49 ]]
```

✏️ **Exercise 4a.** Work out row 3 of the sin/cos table by hand: `sin(3), cos(3), sin(0.03), cos(0.03)` (radians).
<details><summary>answer</summary>[0.141, −0.990, 0.030, 1.000]</details>

✏️ **Exercise 4b.** Add `E[4]` from Phase 3 to sin/cos `P[0]`. Does it match row 0 of `x` above?
<details><summary>answer</summary>[−0.54+0, −0.32+1, 0.41+0, 1.04+1] = [−0.54, 0.68, 0.41, 2.04] ✓</details>

### 🛠 Your turn: `my_code/03_positions.py`

```python
import numpy as np

T = 8
D = 4
np.set_printoptions(precision=3, suppress=True)   # print 3 decimals


def sin_cos_positions(T, D):
    P = np.zeros((T, D))
    for pos in range(T):
        for i in range(0, D, 2):                   # i = 0, 2, 4, ... (jumps by 2)
            angle = pos / (10000 ** (i / D))
            # TODO: P[pos, i] = sin of angle        (np.sin)
            # TODO: P[pos, i + 1] = cos of angle    (np.cos)
    return P


P = sin_cos_positions(T, D)
print(P)

E = np.round(np.random.default_rng(0).normal(0, 1, (10, D)), 2)    # same E as Phase 3
tokens = np.array([4, 7, 4, 9])
x = E[tokens]           # TODO: add the first 4 seat badges: + P[:4]   (P[:4] = rows 0, 1, 2, 3)
print(x)
```
**You should see:** row 1 of P is `[0.841 0.54 0.01 1.]`, and `x` matches the expected output above (the two 4s
are now different).

✅ **You now know:** **P** is a badge for each seat. `x = E[digit] + P[seat]` tells the model both *what* and *where*.

---

## Phase 5: Softmax (scores → percentages)

We need one more tool before attention. Often the model has some **scores** and needs to turn them into
**percentages that add up to 100%**. That's what softmax does.

### Meet e

`e ≈ 2.718` is a special number, like π. `e^x` has two properties we care about:
- it's **always positive**, even when x is negative
- it **grows super fast**: e^1 = 2.7, e^2 = 7.4, e^4 = 54.6

### Softmax in 2 steps

```
1. raise e to each score:       e^score
2. divide each by the total:    e^score / (sum of all of them)
```

✏️ Example, scores `[2, 1, 0.1]`:
```
e^2 = 7.389    e^1 = 2.718    e^0.1 = 1.105        total = 11.213
softmax = [7.389/11.213, 2.718/11.213, 1.105/11.213] = [0.659, 0.242, 0.099]
                                                     = 65.9%, 24.2%, 9.9%   (adds to 100%)
```
Like cutting a pizza: a bigger score gets a much bigger slice.

Expected output (`uv run 04_softmax.py`):
```
softmax       : [0.659 0.242 0.099]  sum = 1.0
softmax(scores * 0.5) = [0.502 0.304 0.194]     <- small gaps: unsure, slices similar
softmax(scores * 1) = [0.659 0.242 0.099]
softmax(scores * 5) = [0.993 0.007 0.   ]       <- big gaps: one slice takes (almost) everything
softmax([1002,1001,1000.1]) = [0.659 0.242 0.099]
```

Two things to notice:
1. **Bigger gaps make it more decisive.** With big gaps, softmax almost picks just one winner. Attention uses this to
   "look at exactly one seat".
2. **Only the gaps matter.** Adding 1000 to every score changes nothing. Code uses this trick: it subtracts the
   biggest score first, so the computer never has to calculate something huge like e^1002.

✏️ **Exercise 5.** softmax([0, 4]) = ? (You'll use this answer in Phase 8.)
<details><summary>answer</summary>e^0 = 1, e^4 = 54.598, total = 55.598 → [0.018, 0.982]</details>

### 🛠 Your turn: `my_code/04_softmax.py`

You'll reuse these two functions in every file from now on.

```python
import numpy as np


def softmax(z):
    """Scores -> percentages that add up to 1."""
    z = z - np.max(z)      # safety trick: only the gaps matter
    e = z                  # TODO: e to the power of each score   (np.exp)
    return e               # TODO: divide e by its total          (np.sum)


def softmax_rows(m):
    """Apply softmax to every row of a grid."""
    out = np.zeros(m.shape)
    for i in range(m.shape[0]):     # m.shape[0] = number of rows
        out[i] = m[i]               # TODO: softmax of row i
    return out


print(np.round(softmax(np.array([2.0, 1.0, 0.1])), 3))
print(np.round(softmax(np.array([0.0, 4.0])), 3))
print(np.round(softmax_rows(np.array([[2.0, 1.0, 0.1], [0.0, 0.0, 0.0]])), 3))
```
**You should see:**
```
[0.659 0.242 0.099]
[0.018 0.982]
[[0.659 0.242 0.099]
 [0.333 0.333 0.333]]
```

✅ **You now know:** softmax turns any scores into percentages, and bigger gaps make it more confident.

---

## Phase 6: Attention (Wq, Wk, Wv): the heart of the transformer

### The classroom story

Picture 8 students sitting in seats 0 to 7. Each holds a card with one digit. The teacher says:
**"Everyone, write down the digit held by your mirror seat."** (Seat 0's mirror is seat 7, seat 1's is seat 6, and so on.)

How would they do it? Every student needs three things:

| Thing | What it says | Made by | Real-life comparison |
|---|---|---|---|
| a **question** (Query) | "I'm looking for seat 7" | `q = x @ Wq` | what you type into a search box |
| a **name tag** (Key) | "I am seat 7" | `k = x @ Wk` | the title on a book's spine |
| a **package** (Value) | "my digit is 8" | `v = x @ Wv` | what's inside the book |

Then:
1. Every student compares their **question** with everyone's **name tag** (a dot product, Phase 1).
   Good match → high score.
2. They turn the scores into percentages (softmax, Phase 5): "I'll pay 98% attention to seat 7."
3. They collect everyone's **packages**, mixed by those percentages, which is mostly seat 7's package.

That's **self-attention**. Every seat asks *"who in here matters to me right now?"* and grabs what it needs.

### The three new knob grids

| Grid | Size | Job |
|---|---|---|
| **Wq** (query) | 16 × 16 = 256 | converts my 16 numbers into my **question** |
| **Wk** (key) | 16 × 16 = 256 | converts my 16 numbers into my **name tag** |
| **Wv** (value) | 16 × 16 = 256 | converts my 16 numbers into my **package** |

They're all 16 × 16 because 16 numbers go in and 16 numbers come out (shape rule, Phase 1).

**Why have separate name tags and packages?** Because what you're **found by** isn't the same as what you
**hand over**. In a library you search by title but take home the story. In our task it's very clear:
- the **name tag** should be about the **seat** ("I'm seat 7")
- the **package** should be about the **digit** ("I'm an 8")

### The video's example, with words

*"Mary went down to the bank to get some cash."* What does **bank** mean: a river bank or a money bank? The word
"bank" sends out a question, the word "cash" has a name tag that matches, and attention pulls in the
"money" meaning. Same machine, different job.

### The math, step by step

For every pair of seats (i = the asker, j = the one being looked at):
```
1. score[i, j] = q_i · k_j / √D       how well seat j's name tag matches seat i's question
2. a[i]        = softmax(score[i])     turn seat i's scores into percentages
3. out[i]      = Σ_j a[i, j] · v_j     seat i's result = packages mixed by percentage
```
(`Σ_j` means "add up over every j".)

All seats at once, as one line:
```
Attention = softmax( Q Kᵀ / √D ) · V
```

**Why divide by √D (= √16 = 4)?** A dot product of 16 pairs can get large. Dividing keeps the scores at a sensible
size, so softmax doesn't start out too extreme.

### ✏️ Worked example: 3 seats, 2 numbers each. Do it on paper first, then run `05_attention.py`

```
x  = [[1,0],      Wq = [[1,0],     Wk = [[0,1],     Wv = [[1,1],
      [0,1],            [0,2]]           [1,0]]           [0,2]]
      [1,1]]
```

**Step 1: questions, name tags, packages** (matrix multiply):
```
Q = x@Wq = [[1,0],[0,2],[1,2]]
K = x@Wk = [[0,1],[1,0],[1,1]]
V = x@Wv = [[1,1],[0,2],[1,3]]
```

**Step 2: scores for seat 0.** q0 = [1,0] dotted with each name tag: k0 → 0, k1 → 1, k2 → 1.
Divide by √2 = 1.414 → `[0, 0.707, 0.707]`

**Step 3: softmax.** e^0 = 1, e^0.707 = 2.028, e^0.707 = 2.028, total = 5.056 → `[0.198, 0.401, 0.401]`

**Step 4: mix the packages.** 0.198·[1,1] + 0.401·[0,2] + 0.401·[1,3] = `[0.599, 2.203]`

Expected output:
```
scores = Q @ K^T / sqrt(2)
 [[0.    0.707 0.707]
 [1.414 0.    1.414]
 [1.414 0.707 2.121]]

attention weights = softmax of each row (each row sums to 1)
 [[0.198 0.401 0.401]
 [0.446 0.108 0.446]
 [0.284 0.14  0.576]]

output = weights @ V
 [[0.599 2.203]
 [0.892 2.   ]
 [0.86  2.292]]
```

✏️ **Exercise 6.** Now do seat 1 (row 1) by hand: scores, percentages, output.
<details><summary>answer</summary>q1 = [0,2]. Dots with the name tags: 2, 0, 2 → ÷1.414 → [1.414, 0, 1.414]. e^: 4.113, 1, 4.113, total 9.226 → [0.446, 0.108, 0.446]. Output = 0.446·[1,1] + 0.108·[0,2] + 0.446·[1,3] = [0.892, 2.0]</details>

### 🛠 Your turn: `my_code/05_attention.py`

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)

# TODO: copy softmax and softmax_rows from your 04_softmax.py here

x = np.array([[1.0, 0.0],
              [0.0, 1.0],
              [1.0, 1.0]])
Wq = np.array([[1.0, 0.0], [0.0, 2.0]])
Wk = np.array([[0.0, 1.0], [1.0, 0.0]])
Wv = np.array([[1.0, 1.0], [0.0, 2.0]])
D = 2

q = x              # TODO: questions    = x @ Wq
k = x              # TODO: name tags    = x @ Wk
v = x              # TODO: packages     = x @ Wv
scores = x         # TODO: q @ k.T / np.sqrt(D)
a = scores         # TODO: softmax of every row
out = a            # TODO: a @ v

print("scores\n", scores)
print("attention\n", a)
print("output\n", out)
```
**You should see** exactly the three grids in the expected output above (row 0 of output = `[0.599 2.203]`).

> **What do `[0.599 2.203]` etc. mean?** Nothing yet. They are the **blended packages** (output), not the
> attention percentages (that's `a`). The knobs above were made up just to practice the mechanics. With
> *meaningful* knobs, the output carries real information. The next example shows that.

### Why attention matters: reversing 3 real digits (`uv run 05b_why_attention.py`)

3 seats hold the digits **5, 2, 9**. We want **9, 2, 5**. To keep the paper math easy, skip the ÷√D this time.

```
name tags k (I am seat j)      questions q (seat i wants mirror seat 2-i, loudly)
seat 0: [1, 0, 0]              seat 0: [0, 0, 5]   "I want seat 2"
seat 1: [0, 1, 0]              seat 1: [0, 5, 0]   "I want seat 1" (the middle is its own mirror)
seat 2: [0, 0, 1]              seat 2: [5, 0, 0]   "I want seat 0"
packages v = the digits: [5, 2, 9]
```

Seat 0, by hand:
1. Scores: q0 · each name tag = [0, 0, 5].
2. Softmax: e^0 = 1, e^0 = 1, e^5 = 148.4, total 150.4 → **[0.007, 0.007, 0.987]**. Seat 0 looks at seat 2.
3. Output: 0.007·5 + 0.007·2 + 0.987·9 = **8.93 ≈ 9** ✅

Expected output:
```
attention weights a:
 [[0.007 0.007 0.987]
 [0.007 0.987 0.007]
 [0.987 0.007 0.007]]
out = a @ v     : [8.927 2.066 5.007]
rounded         : [9 2 5]   <- reversed!
same knobs, input [1, 7, 3] -> [3 7 1]
NO attention (each seat keeps its own digit): [5, 2, 9]   <- not reversed
BLURRY attention (q = 0): every row [0.333 0.333 0.333]
out: [5.333 5.333 5.333]   <- everyone gets the average 5.33, which is useless
```

Three lessons:
- **Without attention, reversing is impossible.** Each seat only knows its own digit, and seat 0's answer lives
  in seat 2.
- **The knobs store *where to look*, not the answer.** The same q and k reverse `[1, 7, 3]` too, so they work
  for any digits.
- **Sharp beats blurry.** If every question is zero, each seat gets the average of everyone, which is useless.
  The loud 5 in the questions makes softmax pick one seat at ~99%.

### What this means for reversing

Seat 0's question should match **only seat 7's name tag**. Then seat 0's percentages become
`[0, 0, 0, 0, 0, 0, 0, 1]` and it receives seat 7's package. Attention is a **learned delivery system**.

In the real model the shapes are: `x` 8×16 → `Q, K, V` 8×16 → `scores` 8×8 → percentages `a` 8×8 → output 8×16.
That 8×8 table `a` is a "who looks at whom" chart.

**Reversing isn't fully explained yet, and that's on purpose.** It comes together over the next phases:

| Phase | Missing piece it adds |
|---|---|
| 6 (here) | attention moves a digit from its mirror seat |
| 7 | **Wo** turns the delivered package into scores for "which digit is this?" |
| 8 | you set every knob **by hand** and get a full 8-digit reverser (1000/1000) |
| 9–14 | the model **finds those knobs by itself** (loss, backprop, training) |
| 15 | you look inside the trained model and see the same mirror pattern it discovered |

✅ **You now know:** **Wq** makes questions, **Wk** makes name tags, **Wv** makes packages. Attention = match
questions to name tags, then collect packages.

---

## Phase 7: Finishing the machine (residual + Wo)

Two last pieces.

### The residual: keep your notes, add the new stuff

```
h = x + attention(x)
```
Each seat **keeps** its original vector and **adds** what attention brought in, like sticking a Post-it with new
info onto your original notes instead of throwing them away. Every real transformer does this. (In Part 4 you'll
see it also helps learning: it's a shortcut for the "blame" to travel back through.)

### Wo: the translator back to digits

**Wo** is a 16 × 10 grid (160 knobs). It converts each seat's 16 numbers into **10 scores**, one for each digit 0–9:
```
logits = h @ Wo           (8 × 16) @ (16 × 10) = (8 × 10)
```
**Logits** is the name for raw scores before softmax. Column d of Wo is a recipe for "how much does this look like
digit d?" Then:
```
probs = softmax(logits)        10 percentages for each seat
prediction = the digit with the highest percentage
```
Why 16 × 10 and not 16 × 16? Because there are exactly 10 possible answers.

### Now the whole machine: follow one digit all the way through

Input `47496358`. Seat 0 must end up saying `8`, which is the digit sitting in seat 7.

| Step | What happens | Formula | Size |
|---|---|---|---|
| 1 | look up "8" in the dictionary | `E[8]` | 16 |
| 2 | seat 7 = "I'm an 8 in seat 7" | `x7 = E[8] + P[7]` | 16 |
| 3 | seat 0 = "I'm a 4 in seat 0" | `x0 = E[4] + P[0]` | 16 |
| 4 | seat 0's question: "I want seat 7" | `q0 = x0 @ Wq` | 16 |
| 5 | seat 7's name tag: "I'm seat 7" | `k7 = x7 @ Wk` | 16 |
| 6 | how well they match | `q0 · k7 / 4` | 1 number (big!) |
| 7 | percentages over all 8 seats | softmax | ≈ `[0,0,0,0,0,0,0,0.98]` |
| 8 | seat 7's package: "digit 8" | `v7 = x7 @ Wv` | 16 |
| 9 | keep notes + add package | `h0 = x0 + 0.98·v7 + …` | 16 |
| 10 | translate to 10 scores | `logits0 = h0 @ Wo` | 10 |
| 11 | pick the highest | softmax → max | **8** ✅ |

### The 6 grids work in two teams

```
 Team WHERE (where should I look?):    P (and E)  →  Wq, Wk   →  attention percentages
 Team WHAT  (what should I say?):      E          →  Wv, Wo   →  the output digit
```

### But wait: where do the right knob settings come from?

Right now all 1216 knobs are random, so the machine guesses garbage. Next, in Phase 8, you'll set the knobs **by
hand** to prove the machine *can* reverse. Then in Part 4 the machine will find the settings **by itself**.

✏️ **Exercise 7.** Match each question to the grid that answers it:
(1) "Which digit is this?" (2) "Which seat am I in?" (3) "Who am I looking for?" (4) "What do I hand over?"
(5) "What's my name tag?" (6) "Which digit should I output?"
<details><summary>answer</summary>(1) E (2) P (3) Wq (4) Wv (5) Wk (6) Wo</details>

✏️ **Exercise 7b.** If each digit were described by 32 numbers instead of 16, how many knobs would there be in total?
<details><summary>answer</summary>E 10·32 + P 8·32 + Wq/Wk/Wv 3·32·32 + Wo 32·10 = 320 + 256 + 3072 + 320 = <b>3968</b></details>

### 🛠 Your turn: start YOUR model, `my_code/model.py` (part 1: the guess)

This is the most important file in the course. You'll finish it in Phase 13.

```python
import numpy as np

V = 10   # digits 0..9
T = 8    # 8 seats
D = 16   # 16 numbers per digit

# TODO: paste softmax and softmax_rows from 04_softmax.py
# TODO: paste to_text from 01_tokens.py


def init_params(seed=0):
    rng = np.random.default_rng(seed)
    s = 1 / np.sqrt(D)                           # 0.25: keeps the starting knobs small
    params = {}
    params["E"] = rng.normal(0, 1, (V, D)) * s   # 10 x 16
    # TODO: P  (8 x 16), Wq (16 x 16), Wk (16 x 16), Wv (16 x 16), Wo (16 x 10)
    #       same pattern, and IN THIS ORDER (so your random numbers match the course's)
    return params


def count_params(params):
    total = 0
    for name in params:
        total = total + params[name].size        # .size = how many numbers are in the grid
    return total


def forward(params, tokens):
    E = params["E"]
    # TODO: also take out P, Wq, Wk, Wv, Wo the same way
    x = E[tokens]           # TODO: + P
    # TODO: q = x @ Wq      (and k with Wk, v with Wv)
    # TODO: scores = q @ k.T / np.sqrt(D)
    # TODO: a = softmax of every row of scores
    # TODO: att = a @ v
    # TODO: h = x + att
    # TODO: logits = h @ Wo
    logits = x              # (delete this line when you've written the real one)
    saved = {}              # TODO: {"x": x, "q": q, "k": k, "v": v, "a": a, "h": h}   (backward needs these)
    return logits, saved


def predict(params, tokens):
    logits, saved = forward(params, tokens)
    return np.argmax(logits, axis=1)             # best digit for each seat


if __name__ == "__main__":                       # only runs when you run THIS file
    params = init_params(0)
    tokens = np.array([4, 7, 4, 9, 6, 3, 5, 8])
    logits, saved = forward(params, tokens)
    print("knobs:", count_params(params))
    print("logits shape:", logits.shape)
    print("guess with random knobs:", to_text(predict(params, tokens)))
```
**You should see:**
```
knobs: 1216
logits shape: (8, 10)
guess with random knobs: 83934261
```
That guess is garbage (it should be `85369474`) because the knobs are random. That's expected! Part 4 fixes it.
If your guess is a different garbage number, check that `init_params` makes the grids in the order E, P, Wq, Wk, Wv, Wo.

✅ **You now know:** the whole forward pass. `x = E + P` → attention → `h = x + attention` → `h @ Wo` → softmax → answer.

---

## Phase 8: Build a reverser BY HAND (no learning yet)

The video points out that you *could* "cheat" and set the knobs by hand so seat 0 listens to seat 7.
Let's do it. Then you'll know **exactly what learning needs to discover**.

### The trick: give everything its own drawer

Make a tiny version: digits {0, 1}, 2 seats, 4 numbers per vector. Each number is a "drawer" with one meaning:
```
[ is-it-a-0 ,  is-it-a-1 ,  am-I-in-seat-0 ,  am-I-in-seat-1 ]
```

Now set every knob by hand:
```
E  = [[1,0,0,0],    digit 0           P = [[0,0,1,0],   seat 0
      [0,1,0,0]]    digit 1                [0,0,0,1]]   seat 1

Wq = [[0,0,0,0],    Wk = [[0,0,0,0],    Wv = [[2,0,0,0],    Wo = [[1,0],
      [0,0,0,0],          [0,0,0,0],          [0,2,0,0],          [0,1],
      [0,0,0,8],          [0,0,1,0],          [0,0,0,0],          [0,0],
      [0,0,8,0]]          [0,0,0,1]]          [0,0,0,0]]          [0,0]]
```
- **Wq:** "I'm in seat 0" → question "I want seat 1" (and the other way round). The 8 makes the question *loud*,
  so softmax picks clearly.
- **Wk:** the name tag just says "I'm in seat j".
- **Wv:** the package is my digit, **doubled**. Why doubled? Because of the residual, each seat still holds its
  *own* digit too. Doubling makes the fetched digit win.
- **Wo:** read the digit drawers as the scores.

### ✏️ Run the whole machine by hand: input `[1, 0]`, should output `[0, 1]`

```
x = E[tokens] + P = [[0,1,1,0],        digit 1 in seat 0
                     [1,0,0,1]]        digit 0 in seat 1
q = x@Wq = [[0,0,0,8],[0,0,8,0]]       seat 0 asks for seat 1, seat 1 asks for seat 0
k = x@Wk = [[0,0,1,0],[0,0,0,1]]       name tags
v = x@Wv = [[0,2,0,0],[2,0,0,0]]       packages: "1" (doubled), "0" (doubled)
scores = q@kᵀ/√4 = [[0,8],[8,0]]/2 = [[0,4],[4,0]]
a = softmax rows   = [[0.018,0.982],[0.982,0.018]]       (Exercise 5!)
att = a@v          = [[1.964,0.036,0,0],[0.036,1.964,0,0]]
h = x + att        = [[1.964,1.036,1,0],[1.036,1.964,0,1]]
logits = h@Wo      = [[1.964,1.036],[1.036,1.964]]
probs              = [[0.717,0.283],[0.283,0.717]]
prediction         = [0, 1]  ✅ reversed!
```

Run `uv run 06_hand_wired.py` to check every line. It also builds a full-size version by hand (10 digits, 8 seats) and tests it:
```
full-size hand-wired model: 1000/1000 sequences reversed perfectly
example: 47496358 -> 85369474
```

**Big idea:** the machine **can** reverse perfectly, *if the knobs are set right*. **Learning = finding knob
settings like these automatically**, starting from random. (And training manages it with only 16 numbers per
digit. The hand-built full-size one needed 18.)

✏️ **Exercise 8.** Run the machine by hand for input `[1, 1]`. What's `h`, and what's the prediction?
<details><summary>answer</summary>x = [[0,1,1,0],[0,1,0,1]]; both packages are [0,2,0,0], so att rows = [0,2,0,0]; h = [[0,3,1,0],[0,3,0,1]]; logits [[0,3],[0,3]] → [1, 1] ✅</details>

### 🛠 Your turn: `my_code/06_hand_wired.py`

Set the knobs by hand and run them through **your own** `forward` from `model.py`. (Your `forward` divides by
`np.sqrt(D)` with D = 16, but this tiny model has D = 4. So for this file we write a small forward that uses the
grid's real size.)

```python
import numpy as np
from model import softmax_rows        # reuse your own function

E = np.array([[1, 0, 0, 0],
              [0, 1, 0, 0]], dtype=float)      # dtype=float -> decimal numbers
P = np.array([[0, 0, 1, 0],
              [0, 0, 0, 1]], dtype=float)
Wq = np.zeros((4, 4))
Wq[2, 3] = 8                                    # "I'm in seat 0" -> "I want seat 1"
# TODO: the other Wq knob ("I'm in seat 1" -> "I want seat 0")
Wk = np.zeros((4, 4))
# TODO: Wk[2, 2] and Wk[3, 3]
Wv = np.zeros((4, 4))
# TODO: Wv[0, 0] and Wv[1, 1]   (doubled!)
Wo = np.zeros((4, 2))
# TODO: Wo[0, 0] and Wo[1, 1]

tokens = np.array([1, 0])
x = E[tokens] + P
# TODO: q, k, v, scores (divide by np.sqrt(4)), a, att, h, logits
# TODO: print a, h, logits and np.argmax(logits, axis=1)
```
**You should see:** `a` = `[[0.018 0.982] [0.982 0.018]]` (rounded), and the prediction `[0 1]` ✅.

**Challenge:** try input `[1, 1]` (Exercise 8). Then try deleting the `2`s in `Wv` (make them `1`). Does it still
reverse? Why not? (Hint: the residual.)

✅ **You now know:** with the right knobs, the machine reverses. Wq/Wk handle *where*, Wv/Wo handle *what*.

### 🔁 Part 3 review
1. Name the 6 grids and say each one's job in five words or fewer.
2. Why do we add `P`? What goes wrong without it?
3. softmax([1, 1, 1]) = ?
4. In attention, which vector do you compare against which, and which one gets handed over?
5. Why does `Wo` have 10 columns?
6. Draw the machine from memory: digits → … → answer.
<details><summary>answers</summary>
1. E: digit dictionary. P: seat badges. Wq: makes questions. Wk: makes name tags. Wv: makes packages. Wo: translates to 10 scores.<br>
2. So that the same digit in different seats gets different vectors. Without it, the model can't tell seats apart, so it can't reverse.<br>
3. [0.333, 0.333, 0.333]: equal scores, equal slices.<br>
4. The question (q) is compared with every name tag (k). The packages (v) get handed over.<br>
5. One score per possible answer (digits 0–9).<br>
6. digits → E + P → x → (q, k, v) → softmax(qkᵀ/√D) → mix v → h = x + att → h @ Wo → softmax → answer.
</details>

---

# PART 4: TEACH THE MACHINE

Now the exciting part: start with **random** knobs and let the machine **find the right settings on its own**.
That takes three tools: a way to measure **how wrong** it is (Phase 9), a way to **improve** (Phase 10), and a way
to know **which knob to blame** (Phase 11).

## Phase 9: Loss (a score for "how wrong")

Like golf: **lower is better**, and 0 is perfect.

For each seat, the model gives 10 percentages. Look at the percentage it gave the **correct** digit:
```
loss = −ln( percentage given to the correct digit )
```

### Meet ln (natural log)

`ln` is the **undo button** for `e^`: if e^x = y then ln(y) = x. What matters here:
- ln(1) = 0 → 100% on the right answer → loss **0** (perfect)
- ln(small number) is very negative → tiny % on the right answer → loss is **big**

Expected output (`uv run 07_loss.py`):
```
confident & right   p[correct] = 0.90   loss = -ln(p) = 0.105
unsure (random)     p[correct] = 0.10   loss = -ln(p) = 2.303
confident & wrong   p[correct] = 0.03   loss = -ln(p) = 3.507
```
- Pure guessing gives 10% to every digit → loss = −ln(0.1) = **2.30**. Remember this number: **every training run
  starts near 2.3.**
- Being **confidently wrong** gets the biggest penalty, like a teacher who takes off extra points for bluffing.

We average the loss over all seats and all examples to get one number. This kind of loss is called **cross-entropy**.

✏️ **Exercise 9.** In Phase 8, the hand-built model gave 71.7% to the correct digit. What's the loss?
<details><summary>answer</summary>−ln(0.717) = 0.333</details>

### 🛠 Your turn: `my_code/07_loss.py`

```python
import numpy as np


def loss_for_one_seat(probs, correct_digit):
    return 0          # TODO: minus the natural log of the percentage on the correct digit   (np.log)


right = np.array([.01, .01, .01, .01, .03, .90, .01, .01, .00, .01])
unsure = np.zeros(10) + 0.10            # ten 10%s
wrong = np.array([.01, .01, .01, .01, .90, .03, .01, .01, .00, .01])

print(f"{loss_for_one_seat(right, 5):.3f}")     # should be 0.105
print(f"{loss_for_one_seat(unsure, 5):.3f}")    # should be 2.303
print(f"{loss_for_one_seat(wrong, 5):.3f}")     # should be 3.507
```

✅ **You now know:** loss = −ln(% on the right answer). 2.3 = random guessing, 0 = perfect.

---

## Phase 10: Gradient descent: learning with just ONE knob (✏️ fully on paper)

Forget the transformer for a minute. Here's the smallest possible "AI": **one knob**, called `w`.
```
prediction = w × x          our example: x = 2, the correct answer is 6
loss = (prediction − 6)²    (squared, so it's always positive)
```
The perfect knob is obviously w = 3. But pretend we don't know that. How would the knob find it?

### The foggy-hill idea

Imagine standing on a hill in thick fog. You want to reach the bottom (low loss), but you can't see. What you
*can* do is feel which way the ground slopes under your feet, and step downhill.

That slope is called the **gradient**. It answers: *"if I turn the knob up a tiny bit, does the loss go up or down,
and by how much?"* For our one-knob AI:
```
gradient = 2 × (w·x − 6) × x
```
- gradient **negative** → turning the knob up lowers the loss → turn it **up**
- gradient **positive** → turn it **down**

### The update rule (this is the leash tug!)

```
new w = w − learning_rate × gradient
```
The **learning rate** is your step size.

✏️ Do it by hand, learning rate = 0.05, starting at w = 0:
```
step 0: pred = 0     loss = 36      grad = 2·(0−6)·2   = −24     new w = 0 − 0.05·(−24) = 1.2
step 1: pred = 2.4   loss = 12.96   grad = 2·(2.4−6)·2 = −14.4   new w = 1.2 + 0.72     = 1.92
step 2: pred = 3.84  loss = 4.666   grad = −8.64                 new w = 2.352
...  creeping toward 3 ✅
```

Expected output (`uv run 08_gradient_1d.py`), three different step sizes:
```
learning rate = 0.05     w: 0 → 1.2 → 1.92 → 2.352 → 2.611 → 2.767   ✅ heading to 3
learning rate = 0.01     w: 0 → 0.24 → 0.461 → 0.664 → 0.851 → 1.023 🐢 too slow ("still waiting next Tuesday")
learning rate = 0.3      w: 0 → 7.2 → −2.88 → 11.23 → −8.52 → 19.13  💥 too big: overshoots and explodes
```
That's the video's dog on a leash, in real numbers.

### Checking a gradient without any formula

Turn the knob a **teeny** bit up, then a teeny bit down, and measure how much the loss changed:
```
gradient ≈ ( loss(w + 0.00001) − loss(w − 0.00001) ) / 0.00002
```
If this matches your formula, the formula is right. We'll use this trick to **prove** our transformer's math is correct.
```
formula gradient at w=1: -16.0
numeric gradient at w=1: -16.00000000010482
```

✏️ **Exercise 10.** Do one step with learning rate 0.3, starting from w = 0. Where does w land? Is that good?
<details><summary>answer</summary>gradient = −24, new w = 0 + 0.3·24 = 7.2 → prediction 14.4, but the answer is 6. It jumped way past!</details>

### 🛠 Your turn: `my_code/08_gradient_1d.py`

Your first learning machine, in plain Python. No NumPy needed!

```python
x = 2.0
target = 6.0


def train(learning_rate, steps=6):
    w = 0.0
    print("learning rate =", learning_rate)
    for step in range(steps):
        prediction = w * x
        loss = (prediction - target) ** 2
        gradient = 0      # TODO: the slope formula from above
        print(f"  step {step}: w={w:7.3f}  loss={loss:8.3f}  gradient={gradient:8.3f}")
        w = w             # TODO: the update rule


train(0.05)
train(0.01)
train(0.3)
# TODO: find the biggest learning rate that still works. (Try 0.2, 0.24, 0.26...)
```
**You should see:** for 0.05, `w` goes `0 → 1.200 → 1.920 → 2.352 …`. For 0.3 it explodes.
(The challenge answer: anything below 0.25 settles down. Can you work out why it's 0.25?)

✅ **You now know:** gradient = which way is downhill. `w = w − learning_rate × gradient`. Step too big = chaos, too small = forever.

---

## Phase 11: Backpropagation (who's to blame?)

Our transformer has **1216 knobs**, not 1, and they're connected in a long chain: E → x → Q, K, V → attention → h → Wo → loss.
How do we find the gradient for **every** knob?

**Backpropagation** = start at the loss and pass the blame **backwards** through the chain, one step at a time.
Like a factory finding a defect: the last worker says "I got bad parts from the worker before me," and the blame walks
back down the line until every worker knows their share.

### The chain rule (gears)

Gear A turns gear B 3× as fast. Gear B turns gear C 2× as fast. So A turns C **3 × 2 = 6×** as fast.
Gradients chain the same way: **multiply them along the chain**.
```
if L depends on u, and u depends on w:     dL/dw = (dL/du) × (du/dw)
```
(`dL/dw` is how we write "the gradient of L with respect to w", meaning how much L changes when w nudges.)

Example: `L = (3w + 1)²`. Inner gear u = 3w + 1, which changes 3× as fast as w. Outer gear L = u², which
changes 2u× as fast as u. At w = 2: u = 7 → dL/dw = 2·7·3 = **42**. (The script confirms: `formula [42.] numeric [42.]`.)

Where each number comes from (nudge and watch):
```
gear 1, u = 3w + 1:   w 2 → 2.001     u 7 → 7.003        u moves 3× as much        → du/dw = 3
gear 2, L = u²:       u 7 → 7.001     L 49 → 49.014001   L moves 14× = 2·7 as much → dL/du = 2u = 14
chain:                dL/dw = 14 × 3 = 42
check:                w 2 → 2.001     L 49 → 49.042009   L moves 42× ✓
```
Why u² moves 2u× as fast: (u + h)² = u² + **2u·h** + h². For a tiny h, h² is tinier still, so the change ≈ 2u·h.

### The 5 blame rules our model needs

Each step in the chain has its own simple rule. You don't need to invent them. Just understand what each one says.
(In code, `dX` means "the blame / gradient for X".)

**Rule 1: softmax + loss → `percentages − correct answer`**
```
d(logits) = probs − onehot(correct)
```
The most useful formula in AI, and the simplest. Example:
```
probs           : [0.2312 0.6285 0.1402]
probs - onehot  : [ 0.2312 -0.3715  0.1402]     (correct answer is position 1)
numeric gradient: [ 0.2312 -0.3715  0.1402]     ✅ matches
```
The correct digit gets a **negative** gradient, so after `w − lr × gradient` its score goes **up**. The wrong ones go
**down**. Exactly what we want!

<details><summary>For the curious: where Rule 1 comes from</summary>

The loss for correct class c is `L = −ln(e^(z_c) / Σ e^(z_j)) = −z_c + ln(Σ e^(z_j))`.
Using "the slope of ln(s) is 1/s" and "the slope of e^z is e^z":
`dL/dz_i = −[1 if i = c] + e^(z_i) / Σ e^(z_j) = p_i − y_i`.
</details>

**Rule 2: matrix multiply `y = x @ W`**
```
dW = xᵀ @ dy        blame for the knobs
dx = dy @ Wᵀ        blame passed further back
```
In words: a knob's blame = (what came in) × (blame that arrived). Big input + big blame = big change.
```
dW formula  x^T @ dy:            dW numeric:
 [[ 0.2338 -0.9363  0.7024]       [[ 0.2338 -0.9363  0.7024]
 [ 0.4677 -1.8726  1.4049]]       [ 0.4677 -1.8726  1.4049]]       ✅ matches
```

**Rule 3: adding (the residual) `h = x + att`**
The blame is **copied to both sides unchanged**: `dx = dh` and `datt = dh`. That's the shortcut: blame
flows straight back without getting smaller.

**Rule 4: softmax inside attention**
```
ds_j = a_j × (da_j − Σ_k a_k × da_k)
```
You don't have to memorize this one. Just know it exists, and that the gradient check (Phase 13) proves our code
gets it right.

**Rule 5: table lookup `x = E[digit]`**
Lookup = one-hot @ E, so Rule 2 says the blame goes **into the row that was used**. If digit 4 appeared twice, row 4
gets both blames added together.

### 🛠 Your turn: `my_code/09_backprop_basics.py`

Build the "nudge and measure" checker and use it to confirm Rule 1. Here you pass a **function** into another
function: write its name **without** brackets, and the other function calls it whenever it needs to.

```python
import numpy as np
from model import softmax


def numeric_grad(f, arr):
    """For each number in arr: nudge it up and down a teeny bit, measure how much f() changes."""
    eps = 0.00001
    g = np.zeros(arr.shape)
    for i in range(len(arr)):
        old = arr[i]
        arr[i] = old + eps
        up = f()
        arr[i] = old - eps
        down = f()
        arr[i] = old                   # put it back!
        g[i] = 0                       # TODO: (up - down) / (2 * eps)
    return g


logits = np.array([1.0, 2.0, 0.5])
correct = 1


def my_loss():
    return 0                           # TODO: -ln of the softmax percentage on the correct option


onehot = np.zeros(3)
onehot[correct] = 1
print("Rule 1 formula :", np.round(softmax(logits) - onehot, 4))
print("numeric        :", np.round(numeric_grad(my_loss, logits), 4))
```
**You should see** both lines say `[ 0.2312 -0.3715  0.1402]`. Your checker agrees with Rule 1!

✅ **You now know:** backprop passes blame backwards using the chain rule, and every step has a small rule.

---

## Phase 12: ✏️ One complete learning step on paper

Before writing the big code, do **one full learning step** by hand, on the tiny model from Phase 8. Small
first, then big.

Setup: input `[1, 0]`, correct answer `[0, 1]`. To keep it short, we only train **Wo**, only look at **seat 0**,
and use learning rate = 0.5.

**Part A: guess (forward).** You did this in Phase 8:
`h[0] = [1.964, 1.036, 1, 0]`, `logits[0] = [1.964, 1.036]`, `probs[0] = [0.717, 0.283]`, loss = −ln 0.717 = **0.333**

**Part B: blame (backward).**
1. Rule 1: `dlogits = probs − onehot(0) = [0.717−1, 0.283−0] = [−0.283, 0.283]`
2. Rule 2: `dWo = h[0]ᵀ @ dlogits`. Each knob's blame = (its input) × (its digit's blame):
```
       blame for digit →   digit 0   digit 1
                           −0.283    0.283
h[0]  1.964             [ −0.556    0.556 ]
      1.036             [ −0.294    0.294 ]
      1                 [ −0.283    0.283 ]
      0                 [  0        0     ]
```

**Part C: nudge.** `Wo_new = Wo − 0.5 × dWo`:
```
[[1,0],[0,1],[0,0],[0,0]] − 0.5·dWo = [[ 1.278, −0.278],
                                       [ 0.147,  0.853],
                                       [ 0.142, −0.142],
                                       [ 0,      0    ]]
```

**Part D: did it help?** Guess again with the new knobs:
```
digit 0: 1.964·1.278 + 1.036·0.147 + 1·0.142 = 2.804
digit 1: 1.964·(−0.278) + 1.036·0.853 + 1·(−0.142) = 0.196
softmax → [0.931, 0.069]     new loss = −ln 0.931 = 0.071   (was 0.333) ✅ less wrong!
```

Check your work: `uv run paper_check.py`.

### 🛠 Your turn: `my_code/paper_step.py`: let the computer do your paper step

```python
import numpy as np
from model import softmax

h0 = np.array([1.964, 1.036, 1.0, 0.0])
Wo = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
correct = 0
lr = 0.5

probs = softmax(h0 @ Wo)
onehot = np.zeros(2)
onehot[correct] = 1
dlogits = probs                       # TODO: Rule 1

dWo = np.zeros((4, 2))
for i in range(4):                    # each input number
    for j in range(2):                # each digit
        dWo[i, j] = 0                 # TODO: Rule 2: (input i) x (blame for digit j)

Wo_new = Wo                           # TODO: the nudge
new_probs = softmax(h0 @ Wo_new)
print("old loss:", round(-np.log(probs[correct]), 3))
print("new loss:", round(-np.log(new_probs[correct]), 3))
```
**You should see:** `old loss: 0.333` and `new loss: 0.071`. (The new loss can be off by 0.001 because `h0` is
rounded.)

**That's it. That's training.** The real model does exactly this for all 1216 knobs, all 8 seats, and 32
examples at a time, about 200 times in a row.

✅ **You now know:** one learning step = guess → loss → blame → nudge. And you've done one with a pencil.

---

## Phase 13: The full model in code (`model.py`)

Now scale up: the same steps for the real 1216-knob model. Open `code/model.py` and read it from top to bottom.
It's written in simple Python: the model handles **one example (8 digits) at a time**.

### The guess (forward pass): 7 lines of real math

You already wrote these in Phase 7:
```python
x = E[tokens] + P                  # (8,16)  Phase 3 + 4
q = x @ Wq                         # (8,16)  Phase 6: questions
k = x @ Wk                         # (8,16)            name tags
v = x @ Wv                         # (8,16)            packages
scores = q @ k.T / np.sqrt(D)      # (8,8)   match questions to name tags
a = softmax_rows(scores)           # (8,8)   percentages
att = a @ v                        # (8,16)  collect packages
h = x + att                        # (8,16)  Phase 7: residual
logits = h @ Wo                    # (8,10)  Phase 7: translate to 10 scores
```

### The blame (backward pass): the same lines in reverse order

| guess line | blame line (which Phase 11 rule) |
|---|---|
| `loss = average of −ln(probs[i, correct])` | `dlogits = probs − onehot`, then `÷ 8` (Rule 1. ÷8 because we averaged over 8 seats) |
| `logits = h @ Wo` | `dWo = h.T @ dlogits`, `dh = dlogits @ Wo.T`  (Rule 2) |
| `h = x + att` | `dx = dh.copy()`, `datt = dh`  (Rule 3) |
| `att = a @ v` | `da = datt @ v.T`, `dv = a.T @ datt`  (Rule 2) |
| `a = softmax_rows(scores)` | for each row i: `dscores[i] = a[i] * (da[i] − np.sum(da[i] * a[i]))`, then `÷ √D`  (Rule 4) |
| `scores = q @ k.T` | `dq = dscores @ k`, `dk = dscores.T @ q`  (Rule 2) |
| `q, k, v = x @ Wq, Wk, Wv` | `dWq = x.T @ dq` (same for k, v), `dx = dx + dq @ Wq.T + dk @ Wk.T + dv @ Wv.T`  (Rule 2) |
| `x = E[tokens] + P` | for each seat i: `dE[tokens[i]] += dx[i]` (Rule 5), `dP = dx` |

Notice that `dx` collects blame from **two** places: the residual shortcut and the Q/K/V path. Whenever something
is used twice, its blames add up.

**Batches:** training uses 32 examples per step. `batch_loss_and_grads` simply runs `loss_and_grads` on each of
the 32 examples with a `for` loop and **averages** the losses and the gradients. Simple!

### Prove your math is right: `uv run 10_gradcheck.py`

This uses the "nudge a knob a teeny bit" trick from Phase 10 on random knobs and compares the result with our formulas:
```
total parameters: 1216
  E  10 x 16 = 160
  P   8 x 16 = 128
  Wq 16 x 16 = 256
  Wk 16 x 16 = 256
  Wv 16 x 16 = 256
  Wo 16 x 10 = 160

loss at random start: 2.4494   (ln 10 = 2.3026)

E   worst relative error = 5.0e-09   OK
P   worst relative error = 1.5e-08   OK
Wq  worst relative error = 1.7e-08   OK
Wk  worst relative error = 2.9e-08   OK
Wv  worst relative error = 1.7e-09   OK
Wo  worst relative error = 6.6e-10   OK
```
`5.0e-09` means 0.000000005, which is basically zero difference. If you ever see "BUG!", it tells you exactly
which grid's blame is wrong.

Also notice: the random model's loss is **2.45**, close to 2.3, which means pure guessing (Phase 9). ✅

### 🛠 Your turn: finish YOUR `my_code/model.py` (part 2: the blame)

Add these two functions to your `model.py` from Phase 7, **above** the `if __name__ == "__main__":` line.
Follow the table above line by line.

```python
def loss_and_grads(params, tokens, targets):
    Wq = params["Wq"]
    Wk = params["Wk"]
    Wv = params["Wv"]
    Wo = params["Wo"]
    logits, s = forward(params, tokens)          # s = the saved in-between values
    probs = softmax_rows(logits)

    # ----- loss -----
    loss = 0
    for i in range(T):
        loss = loss - 0              # TODO: np.log of probs[i, targets[i]]
    loss = loss / T

    # ----- blame, in reverse order -----
    dlogits = probs.copy()
    for i in range(T):
        dlogits[i, targets[i]] = dlogits[i, targets[i]] - 1     # Rule 1: probs - onehot
    dlogits = dlogits / T

    dWo = s["h"].T @ dlogits                     # Rule 2
    dh = dlogits @ Wo.T

    # TODO Rule 3:  dx = dh.copy()   and   datt = dh
    # TODO Rule 2:  da = datt @ s["v"].T     and   dv = s["a"].T @ datt
    # TODO Rule 4:  dscores = np.zeros((T, T)), then the loop over rows from the table, then / np.sqrt(D)
    # TODO Rule 2:  dq = dscores @ s["k"]    and   dk = dscores.T @ s["q"]
    # TODO Rule 2:  dWq, dWk, dWv  (each is s["x"].T @ something)
    # TODO          dx = dx + dq @ Wq.T + dk @ Wk.T + dv @ Wv.T
    # TODO Rule 5:  dE = np.zeros(params["E"].shape), loop over seats i: dE[tokens[i]] += dx[i]
    # TODO          dP = dx

    grads = {"E": dE, "P": dP, "Wq": dWq, "Wk": dWk, "Wv": dWv, "Wo": dWo}
    return loss, grads


def batch_loss_and_grads(params, many_tokens, many_targets):
    B = len(many_tokens)
    total_loss = 0
    total_grads = {}
    for name in params:
        total_grads[name] = np.zeros(params[name].shape)
    for b in range(B):
        loss, grads = loss_and_grads(params, many_tokens[b], many_targets[b])
        total_loss = total_loss + loss / B
        # TODO: for each name in grads, add grads[name] / B onto total_grads[name]
    return total_loss, total_grads


def save(params, path):
    np.savez(path, **params)        # ** = save every name in the dictionary


def load(path):
    data = np.load(path)
    params = {}
    for name in data.files:
        params[name] = data[name]
    return params
```

**Test it with the course's checker.** It will test YOUR model:
```bash
cp ../code/10_gradcheck.py .     # copy the checker into my_code/
uv run 10_gradcheck.py           # "import model" now loads YOUR model.py
```
**You should see:** `loss at random start: 2.4494` and `OK` on all 6 lines. If a line says `BUG!`, re-check that
grid's blame lines in the table. Getting all six OKs means you have written backpropagation by hand. 🎉

✅ **You now know:** `model.py` = the forward pass (7 lines) + the backward pass (the same lines in reverse) + a proof that it's correct.

---

## Phase 14: Training!

The whole of "AI training" is this loop:

```python
params = init_params()                                   # all 1216 knobs random
for step in range(600):
    x = rng.integers(0, 10, (32, 8))                     # 1. new homework: 32 examples
    y = x[:, ::-1]                                       #    and their answers
    loss, grads = batch_loss_and_grads(params, x, y)     # 2. guess + 3. blame
    for name in params:
        params[name] = params[name] - LEARNING_RATE * grads[name]   # 4. nudge every knob downhill
```

`code/train.py` has its **settings at the top**, so experimenting just means changing a number:
```python
STEPS = 600               # how many learning steps
LEARNING_RATE = 0.5       # how hard to tug the leash
BATCH_SIZE = 32           # examples per step
POSITIONS = "learned"     # "learned", "sin" or "none"
USE_FFN = False           # True = add the feed-forward block (Phase 17)
SEED = 0                  # which random start
SAVE_TO = "weights.npz"   # the brain file
```

Run `uv run train.py`:
```
parameters: 1216   lr: 0.5   batch: 32   positions: learned   ffn: False
 step    loss   digit-acc   sequence-acc
    1   2.352       9.6%         0.0%        <- random guessing (loss ≈ 2.3, 10% right)
   50   2.287      16.2%         0.0%
  100   2.155      22.7%         0.0%        <- stumbling around...
  150   0.994      76.2%         9.0%        <- "AHA!" attention discovers the mirror pattern
  200   0.019     100.0%       100.0%        <- perfect
  ...
  600   0.001     100.0%       100.0%
saved weights to weights.npz
```

How to read it:
- **digit-acc** = % of single digits right. **sequence-acc** = % of whole 8-digit numbers 100% right.
- These are tested on 1000 numbers the model **never practiced on**, so it really learned the rule.
- Look at the shape: a long flat stretch, then a **sudden drop**. The video describes this as the moment
  "the machine crosses that invisible line from guessing into knowing." The PDP-11 got there in ~350 steps
  using whole-number math. Ours takes ~200.
- The final knob settings are saved in `weights.npz`, the AI's "brain file".

On your laptop it takes about 3 seconds. The 1979 computer took 3½ minutes.

### 🛠 Your turn: `my_code/train.py`

```python
import numpy as np
import model                 # YOUR model.py

STEPS = 600
LEARNING_RATE = 0.5
BATCH_SIZE = 32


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
rng = np.random.default_rng(100)
test_x = rng.integers(0, 10, (1000, 8))         # the exam: made FIRST, never trained on

for step in range(1, STEPS + 1):
    x = rng.integers(0, 10, (BATCH_SIZE, 8))
    y = x                                       # TODO: every row reversed
    # TODO: loss, grads = ... (your batch function)
    # TODO: nudge every knob: for name in params: ...

    if step == 1 or step % 50 == 0:
        digit_acc, seq_acc = accuracy(params, test_x)
        print(f"{step:5d}  {loss:6.3f}   {digit_acc:8.1%}   {seq_acc:10.1%}")

model.save(params, "weights.npz")
print("saved weights to weights.npz")
```
**You should see the exact same numbers as the course** (`2.352`, `9.6%` at step 1 … `100.0%` at step 200),
because the seeds (0 and 100) and the order of the random numbers are the same. If your numbers differ but still
reach 100%, your model works. Something is just in a different order.

✅ **You now know:** training = repeat (guess → loss → blame → nudge) a few hundred times. You just trained a transformer!

### 🔁 Part 4 review
1. What loss does a model that guesses randomly between 10 options have? Why?
2. Write the update rule from memory.
3. What happens if the learning rate is too big? Too small?
4. What's the gradient of softmax + loss with respect to the logits?
5. How do you check that a gradient formula is correct without trusting it?
6. What are the 4 steps inside every training step?
<details><summary>answers</summary>
1. ln(10) ≈ 2.30, because it gives 10% to the right answer and −ln(0.1) = 2.30.<br>
2. w = w − learning_rate × gradient.<br>
3. Too big: it overshoots and explodes (nan). Too small: it barely moves.<br>
4. probs − onehot(correct).<br>
5. Nudge the knob a teeny bit up and down, measure the loss change, divide, and compare (gradient check).<br>
6. Guess (forward) → loss → blame (backward) → nudge (update).
</details>

---

# PART 5: EXPLORE

## Phase 15: Use it, then look inside its brain

### Reverse your own number

```bash
uv run reverse.py 47496358
```
```
input   : 47496358
model   : 85369474
correct : 85369474  ✅

confidence per output position:
  pos 0: digit 8   99.9%
  pos 1: digit 5  100.0%
  ...
```
Try your own numbers. It always needs exactly 8 digits.

### 🛠 Your turn: `my_code/reverse.py`

```python
import sys
import numpy as np
import model                         # YOUR model

params = model.load("weights.npz")   # the brain file YOUR train.py saved

if len(sys.argv) > 1:                # sys.argv = the words typed after "uv run reverse.py"
    digits = sys.argv[1]             # e.g. "47496358" (a string)
else:
    digits = "47496358"

tokens = []
for ch in digits:
    tokens.append(0)                 # TODO: turn the character ch into a whole number (int)
tokens = np.array(tokens)

logits, saved = model.forward(params, tokens)
probs = model.softmax_rows(logits)
guess = np.argmax(probs, axis=1)

print("input  :", digits)
print("model  :", model.to_text(guess))
print("correct:", digits[::-1])
# TODO: loop over the 8 seats and print each seat's digit and its percentage, e.g.
#       print(f"  pos {i}: digit {guess[i]}  {probs[i, guess[i]]:6.1%}")
```
**You should see:** `model  : 85369474`, with about 99.9% confidence on every seat.

**Bonus:** copy the two "look inside" tools and run them on YOUR brain file:
```bash
cp ../code/look_inside.py ../code/meet_the_weights.py .
uv run look_inside.py
uv run meet_the_weights.py
```
If you got the same training numbers as the course, you'll see the same diagonal.

### Who looks at whom? (`look_inside.py`)

Print the 8×8 attention percentages `a`. Each row is an output seat, and each column is the input seat it looks at:
```
        in0  in1  in2  in3  in4  in5  in6  in7
out0     .    .  0.01   .    .    .  0.01 0.98    -> looks at in7
out1     .    .    .    .    .    .  0.99 0.01    -> looks at in6
out2     .    .  0.03   .    .  0.96   .    .     -> looks at in5
out3     .  0.01   .  0.02 0.96   .    .    .     -> looks at in4
out4     .    .    .  0.94 0.04   .  0.02   .     -> looks at in3
out5     .    .  0.98   .    .  0.02   .    .     -> looks at in2
out6     .  0.99   .    .  0.01   .    .    .     -> looks at in1
out7   0.98 0.01   .    .    .    .    .    .     -> looks at in0

                ██
              ██
            ██
          ██
        ██
      ██
    ██
  ██
```
**That diagonal line IS the reversal rule.** Seat 0 looks at seat 7, seat 1 at seat 6, and so on. Nobody programmed
it. It came from hundreds of tiny "be a little less wrong" nudges.

### Open up the 6 grids (`meet_the_weights.py`)

What do the trained knobs look like? Print `E[4]`:
```
E[4] (the 16 numbers that mean 'digit 4') after training:
[-0.4 -0.1  0.8  0.6  0.1 -0.8  0.5  0.4  0.7 -0.1  1.  -0.4  0.1  0.8 -0.2  0.5]
```
That looks like random noise! A single grid on its own rarely means anything. The secret is to **multiply
each team together** (the two teams from Phase 7), and then the rules appear.

#### Team WHERE: `(P @ Wq) @ (P @ Wk)ᵀ / 4`

That's "seat i's question" dotted with "seat j's name tag", for every pair of seats. It gives an 8×8 table of how much
seat i wants to look at seat j:
```
BEFORE training  (row = asking seat, column = seat being looked at)
[[-0.  -0.   0.  -0.1 -0.1 -0.  -0.1  0. ]
 [-0.1 -0.   0.   0.2 -0.   0.   0.3  0. ]
 ...                                            all ≈ 0: no preferences yet
   biggest in each row -> [2 6 3 6 4 7 0 6]          (random)

AFTER training
[[-1.3 -1.9  1.3 -2.8 -4.1  0.3  1.7  6.8]      seat 0 → wants seat 7 most
 [-2.4 -7.  -4.   4.  -0.3  0.9  9.   2.4]      seat 1 → seat 6
 [-0.6 -3.3  2.1 -0.8 -4.4  5.7  0.3 -0.2]      seat 2 → seat 5
 [-1.1  3.2 -2.7  4.7  7.8 -4.5 -0.3 -4.6]      ...
 [-3.8 -0.1 -5.2  8.8  5.4 -1.3  3.6 -3.1]
 [ 0.7  0.6  5.5 -5.3 -2.8  2.3 -4.1  0.9]
 [ 2.8  8.3  0.4 -0.9  4.  -4.3 -7.5 -4.1]
 [ 5.7  1.2  0.2 -4.2 -1.8 -0.6 -2.3 -2. ]]
   biggest in each row -> [7 6 5 4 3 2 1 0]
   reversal needs       -> [7 6 5 4 3 2 1 0]   ✅
```
**P, Wq and Wk together learned "seat i looks for seat 7 − i".** A gap of 4 points means e^4 ≈ 55× more attention (Phase 5).

#### Does the digit itself matter for where to look?
```
after training, digit-vs-digit scores range only -1.1 .. 0.7  (small = digits barely matter)
compare: position-vs-position scores range -7.5 .. 9.0
```
The model learned to **mostly ignore what the digits are when deciding where to look**, which is exactly right for
reversing. In the video's words: "look past what the numbers are and start to internalize where they go."

#### Team WHAT: `E @ Wv @ Wo`

If a seat grabs digit d's package, what does that package vote for? It gives a 10×10 table:
```
AFTER training  (row = digit grabbed, column = vote for output digit)
[[ 11.3  -6.2   2.7  -5.2   2.7  -7.5   2.5   1.9  -9.5  -0.4]     grabbed 0 → votes 0 (11.3)
 [ -5.1  12.7  -6.5   4.3   4.1  -4.4   2.2   0.7   1.7  -5.4]     grabbed 1 → votes 1 (12.7)
 [  2.6  -7.9  12.  -11.7   2.6   3.6  -8.8  -4.   -0.7  -0.2]     ...
 ...
 [  1.1  -5.    0.8   4.5  -7.    4.7  -5.7   1.7  -6.9  13. ]]    grabbed 9 → votes 9 (13.0)
   biggest in each row -> [0 1 2 3 4 5 6 7 8 9]
   copying needs        -> [0 1 2 3 4 5 6 7 8 9]   ✅
```
**E, Wv and Wo together learned "say the digit you grabbed".** Before training, this table was all small random numbers.

#### Both teams together
```
WHERE (P·Wq·Wk):  seat i looks at seat 7 − i     → grab
WHAT  (E·Wv·Wo):  say the digit you grabbed      → copy
                  = reversal 🎉
```
That's the **same plan you built by hand in Phase 8**, rediscovered by training on its own. The only difference:
training spread each rule across all 16 numbers instead of using neat labeled drawers.

✏️ **Exercise 15.** In the WHAT table, why are there big **negative** numbers too (e.g. grabbed 2 → −11.7 for digit 3)?
<details><summary>answer</summary>Softmax only cares about the gaps between scores (Phase 5). Pushing the wrong digits down helps just as much as pushing the right one up, so training does both. That's why the model ends up 99.9% sure.</details>

✅ **You now know:** you can read a trained AI's "brain". Multiply the team grids together and the learned rules appear.

---

## Phase 16: Experiments (break it on purpose)

The best way to understand something is to break it and watch what happens.

**How:** open `code/train.py`, change **one** setting at the top, run `uv run train.py`, and watch the log.
Change it back afterwards. (Each run overwrites `weights.npz`, so re-run with the normal settings before
using `reverse.py` again.)

| Change this setting | What happens | Lesson |
|---|---|---|
| `LEARNING_RATE = 0.01` | after 600 steps: loss 2.316, 11% | leash too soft: still waiting next Tuesday (with `STEPS = 20000` it does reach 100%, around step 12,000. That takes ~2 minutes) |
| `LEARNING_RATE = 20` | loss turns into `nan` ("not a number"). You may also see a `RuntimeWarning`, which is the explosion | leash too hard: the numbers explode |
| `POSITIONS = "none"` | stuck at ~31% digits, **0%** whole numbers | **without seat badges, reversing is impossible** |
| `POSITIONS = "sin"` | 100% by step ~300 | sin/cos badges (Phase 4, option A) work too |
| `SEED = 5` | different random start, same kind of curve | the "aha" moment happens every time |
| `BATCH_SIZE = 4` | still learns, about as fast here | only 4 examples per step makes the blame noisier, but this task is easy |

Your numbers should match:
```
LEARNING_RATE = 0.01     step 600   loss 2.316    11.2%     0.0%
LEARNING_RATE = 20       step 100   loss nan      10.3%     0.0%
POSITIONS = "none"       step 600   loss 1.875    30.9%     0.0%
POSITIONS = "sin"        step 300   loss 0.005   100.0%   100.0%
```

### 🛠 Your turn: add the POSITIONS setting to YOUR `my_code/train.py`

1. Add `POSITIONS = "learned"` at the top.
2. After `params = model.init_params(0)`, add: if `POSITIONS == "none"`, set `params["P"]` to `np.zeros((8, 16))`.
3. In the nudge loop, **skip** `"P"` when `POSITIONS == "none"` (so the badges stay zero). Hint: `if name == "P" and POSITIONS == "none": continue`.
   (`continue` = skip the rest of this loop round.)
4. Run it with `"none"`. You should get the same 30.9% as the table.

**Challenge:** add `"sin"` too, by copying `sin_cos_positions` from your Phase 4 file (with D = 16).

✏️ **Exercise 16.** Why can't `POSITIONS = "none"` ever work? Hint: without badges, how is seat 0 different from seat 7?
<details><summary>answer</summary>Without P, a seat's vector depends only on its digit. So seat 0 and seat 7 have no way to know they're different seats, and they can't know they should grab from different places. Same digit = same question = same answer.</details>

✅ **You now know:** learning rate and position info make or break training.

---

## Phase 17: The feed-forward block (what real transformers add)

The video's model skips one piece that every real transformer has: a **feed-forward block** after attention.
```
h  = x + Attention(x)                    (we have this)
h2 = h + FFN(h)                          NEW
FFN(h) = ReLU(h @ W1 + b1) @ W2 + b2     a tiny 2-layer network, run on each seat separately
ReLU(z) = max(z, 0)                      negatives become 0, positives stay
```
- **Attention** moves information **between** seats ("go get stuff").
- **Feed-forward** processes information **inside** each seat ("think about what you got"). In big AIs, most of the
  knobs, and most of the "facts", live here.
- Reversing only needs "go get stuff", which is why the video's model doesn't need it.
- `b1` and `b2` are **biases**: extra knobs that get added on, like a starting score.

New knobs: `W1 16×64 + b1 64 + W2 64×16 + b2 16 = 2128`, so the total is **3344**.

New blame rules (built from Phase 11):
- `dW2 = rᵀ @ dh2`, `dr = dh2 @ W2ᵀ` (Rule 2)
- `dz = dr × (z > 0)`: ReLU only passes blame where it was "switched on"
- `dW1 = hᵀ @ dz`, `dh += dz @ W1ᵀ` (Rule 2 + Rule 3)
- biases: `db = the incoming blame, added up`

```bash
uv run model_ffn.py          # gradient check for all 10 grids → all OK
# then in train.py set USE_FFN = True and run:
uv run train.py              # 3344 knobs, 100% by step ~200
uv run reverse.py 12345678   # reverse.py notices the extra knobs and uses model_ffn automatically
```

### 🛠 Challenge: add feed-forward to your own model

Copy your `my_code/model.py` to `my_code/model_ffn.py` and add the 4 new knobs and the NEW lines (compare with
`code/model_ffn.py`, where every new line is marked `NEW`). Check it by running the gradient check against it.
Biases are 1-D lists, so in the checker use `arr[i]` instead of `arr[i, j]` for them. `code/model_ffn.py` shows
how at its bottom.

✏️ **Exercise 17.** ReLU of `[−1.5, 0.3, 2.0, −0.1]` = ? Which positions let blame through?
<details><summary>answer</summary>[0, 0.3, 2.0, 0]. Only the 2nd and 3rd (the ones that were positive) let blame through.</details>

✅ **You now know:** a real transformer layer = attention (gather) + feed-forward (think).

---

## Phase 18: From here to ChatGPT

You now understand every core piece of a real transformer. Big AIs are the **same idea, scaled up**:

| Our model | ChatGPT-style model | Why |
|---|---|---|
| 1 layer | ~100 layers stacked | each layer improves on the last one |
| 1 attention head | many heads per layer | each head can look for a different kind of relationship |
| no LayerNorm | LayerNorm in every layer | keeps numbers from growing out of control in deep stacks |
| sees all 8 digits, answers all at once | **causal mask**: each word can only see earlier words | so it can write one word at a time |
| 10 tokens | ~100,000 word-pieces | |
| simple nudge (`w −= lr × gradient`) | the "Adam" optimizer | smarter step sizes for each knob |
| 1216 knobs | billions | same math, way more of it |

The video's big point: **none of this is magic.** It's "representation, routing, arithmetic, and correction."
The 1979 PDP-11 did all of it using only whole numbers (no decimals!): 8 bits after the "binary point" for the
guess, and 15 bits for the blame, because blame needs more precision.

### Challenges for later
1. Add a **causal mask** (set `scores[i, j] = −∞` whenever j > i) and watch reversal fail. Why does it fail?
   (Seat 0 needs seat 7, but now it can't see it.)
2. Train it to **sort** the digits instead of reversing them. Does it still work? Does `USE_FFN = True` help?
3. Add a **second attention head** (a second set of Wq, Wk, Wv, with the outputs joined together).
4. Write the **Adam** optimizer and see if it learns in fewer steps.

### 🔁 Part 5 review
1. In the attention chart after training, what pattern do you see, and what does it mean?
2. Why don't single grids (like `E[4]`) look meaningful, and what do you do instead?
3. What does attention do, and what does feed-forward do?
4. Name two things big models have that ours doesn't.
<details><summary>answers</summary>
1. A diagonal from top-right to bottom-left: output seat i looks at input seat 7 − i. That's the reversal rule.<br>
2. Each rule is spread across many numbers. Multiply the team grids together (P·Wq·Wk for "where", E·Wv·Wo for "what") and the rule shows up.<br>
3. Attention moves information between seats. Feed-forward processes it inside each seat.<br>
4. Any two of: many layers, many heads, LayerNorm, a causal mask, huge vocabularies, the Adam optimizer, billions of knobs.
</details>

---

# PART 6: THE MODEL BUILDER'S PLAYBOOK

You've built one model. This part turns what you did into a **method you can reuse** for every model you build
next. Come back to it every time you start a new project.

## Phase 19: The recipe for building ANY model

Everything you did in this book follows 8 steps. Every AI project, big or small, goes through the same ones:

| # | Step | The question to ask | What we did here |
|---|---|---|---|
| 1 | **Task** | What exactly goes in, and what should come out? | 8 digits in → the same 8 reversed |
| 2 | **Data** | Where do examples come from? How many can I get? | generated free and unlimited (`make_batch`) |
| 3 | **Tokens** | How do I turn the input into ID numbers? | digit d → token d, vocabulary of 10 |
| 4 | **Architecture** | What machine shape fits the task? | embeddings + 1 attention layer + output layer |
| 5 | **Loss** | How do I score "how wrong"? | cross-entropy on each output digit |
| 6 | **Training** | Learning rate? Batch size? How many steps? | SGD, lr 0.5, batch 32, 600 steps |
| 7 | **Evaluate** | Does it work on examples it **never saw**? | 1000 held-out numbers → 100% |
| 8 | **Inspect** | *What* did it learn, and *why* does it work? | attention chart + team grids |

**Architecture tips** (step 4). Ask what the task needs:
- Does output depend on **position**? → you need positional encoding (Phase 16 proved it).
- Does each output need info from **other places** in the input? → you need attention.
- Does it need to **compute** something new from what it gathered (like adding or comparing)? → add feed-forward.
- Will it **generate** one token at a time, like text? → add a causal mask.

**Start tiny, always.** We used 16 numbers per token and 1 layer. Get a small model working first, then grow it.
A tiny model that works teaches you more than a huge one that doesn't.

✏️ **Exercise 19.** Fill in the 8-step table for a new task: "input two 3-digit numbers, output their sum."
<details><summary>one possible answer</summary>
1. Task: "123+456" → "579". 2. Data: generate random pairs and compute the sums (free, unlimited). 3. Tokens: digits 0–9 plus a "+" token, so 11 tokens. 4. Architecture: positions + attention (each output digit needs digits from both numbers) + feed-forward (to actually do the adding and carrying). Probably more than 1 layer, because carries pass from one column to the next. 5. Loss: cross-entropy on each output digit. 6. Training: start with lr 0.5, batch 32, and adjust. 7. Evaluate: pairs never seen in training. 8. Inspect: does each output digit attend to the matching column of both numbers?
</details>

---

## Phase 20: Debugging: when training goes wrong

Your future models **will** break. Everyone's do. Pros just check things in a smart order. Here's the checklist,
and you've already used every item in this book:

| # | Check | How | What "good" looks like (from this book) |
|---|---|---|---|
| 1 | **Starting loss** | look at step 1 | ≈ ln(vocabulary size). We had 2.35 vs ln 10 = 2.30 ✅ |
| 2 | **Gradients correct?** | gradient check (Phase 13) | tiny errors like `1e-8` |
| 3 | **Shapes right?** | print `.shape` after every line | `(B, 8, 16)`, `(B, 8, 8)`, `(B, 8, 10)` |
| 4 | **Learning rate** | try 0.01, 0.1, 0.5, 2 … | 0.5 was good, 0.01 too slow, 20 exploded |
| 5 | **Can it learn at all?** | train on just a few examples, over and over | it should memorize them (loss → ~0). If not, there's a bug |
| 6 | **Unseen data** | test on held-out examples | as good as on the training data |
| 7 | **Look inside** | print attention and the team grids | patterns that make sense |

### Reading a loss curve

| What you see | What it usually means | You saw it in |
|---|---|---|
| flat near ln(V), then a sudden drop | **normal!** The model found the trick | default `train.py` |
| stays flat near ln(V) forever | learning rate too small, or a bug | `LEARNING_RATE = 0.01` |
| goes down a bit, then gets stuck | the model is **missing information** it needs | `POSITIONS = "none"` (stuck at 1.875) |
| becomes `nan` | learning rate too big, the numbers exploded | `LEARNING_RATE = 20` |
| training great, unseen data bad | **memorizing** instead of learning the rule (called *overfitting*) | (not here: our data is unlimited) |

**Golden rule:** change **one thing at a time** and write down what happened. That's how scientists work, and
it's how you'll find bugs fast.

---

## Phase 21: The same model in PyTorch

You did everything by hand so you'd understand it. Real projects use **PyTorch**, a library that does the
boring parts for you. The biggest one is the **entire backward pass**: PyTorch works out every gradient
automatically. That's called **autograd**.

Because you built it by hand first, PyTorch isn't magic to you. Here's the translation:

| What you wrote by hand | PyTorch | Notes |
|---|---|---|
| `E = rng.normal(...)` | `nn.Parameter(torch.randn(...))` | a knob grid PyTorch will train |
| `x @ Wq` | `x @ self.Wq` | the same! |
| your `softmax` | `torch.softmax(z, dim=-1)` | |
| softmax + `−ln p[correct]` + average | `F.cross_entropy(logits, targets)` | all in one |
| **your whole backward pass** (Phase 13) | `loss.backward()` | **one line** |
| `params[name] -= lr * grads[name]` | `opt = torch.optim.SGD(model.parameters(), lr=0.5)` then `opt.step()` | |
| starting each step fresh | `opt.zero_grad()` | PyTorch adds up blame, so you clear it each step |

The model in PyTorch (from `code/torch_version.py`). PyTorch uses a **class**, which is new: a class is a
bundle that keeps the knobs (made in `__init__`) together with the guess function (`forward`). `self.Wq` just
means "this model's Wq". Read it as the same 6 grids and the same 7 lines, packed into one box:
```python
class ReverseTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        s = 1 / D ** 0.5
        self.E  = nn.Parameter(torch.randn(V, D) * s)
        self.P  = nn.Parameter(torch.randn(T, D) * s)
        self.Wq = nn.Parameter(torch.randn(D, D) * s)
        self.Wk = nn.Parameter(torch.randn(D, D) * s)
        self.Wv = nn.Parameter(torch.randn(D, D) * s)
        self.Wo = nn.Parameter(torch.randn(D, V) * s)

    def forward(self, tokens):                    # the same 7 lines as model.py
        x = self.E[tokens] + self.P
        q, k, v = x @ self.Wq, x @ self.Wk, x @ self.Wv
        a = torch.softmax(q @ k.transpose(1, 2) / D ** 0.5, dim=-1)
        h = x + a @ v
        return h @ self.Wo

# the training loop
for step in range(600):
    loss = F.cross_entropy(model(xb).reshape(-1, V), yb.reshape(-1))   # guess + loss
    opt.zero_grad()                                                    # clear old blame
    loss.backward()                                                    # blame
    opt.step()                                                         # nudge
```

Run it (PyTorch is optional, so this command downloads it just for this run):
```bash
cd code
uv run --no-project --python 3.12 --with torch --with numpy torch_version.py
```

The script proves that your hand-built model and PyTorch are **the same thing**:
```
1. your trained knobs inside PyTorch
   NumPy prediction  : 85369474
   PyTorch prediction: 85369474
   biggest logit difference: 3.0e-06

2. PyTorch autograd vs your hand-written gradients
   loss: yours 2.449361   PyTorch 2.449361
   E  biggest difference 1.4e-17
   P  biggest difference 9.5e-18
   Wq biggest difference 1.1e-18
   Wk biggest difference 1.7e-18
   Wv biggest difference 6.9e-18
   Wo biggest difference 2.8e-17

3. training a fresh PyTorch model
   step    1  loss 2.366  digit-acc   8.8%  sequence-acc   0.0%
   step  100  loss 2.069  digit-acc  27.4%  sequence-acc   0.0%
   step  200  loss 0.014  digit-acc 100.0%  sequence-acc 100.0%
   ...
```
Section 2 is the big one. `loss.backward()` computed **exactly the same gradients** as the backward pass you wrote
yourself (a difference of 0.00000000000000001). Now you know what that one line does.

**From now on, use PyTorch for new models**, and you'll always know what's happening underneath.

---

## Phase 22: What carries over + your next projects

### Everything here is reused everywhere

| Idea from this book | Where it shows up in real AI |
|---|---|
| tokens + embeddings | every language model: words and word-pieces become vectors. Image models cut pictures into patches and embed those |
| positional encoding | every transformer: text, images, audio |
| attention (Q, K, V) | ChatGPT, Claude, image transformers, speech recognition, translation |
| softmax + cross-entropy | any model that picks from options: next word, image label, yes/no |
| gradient descent + backprop | nearly every neural network ever trained |
| residual connections | almost every deep network |
| held-out test data | all of machine learning |
| looking inside (attention charts, multiplying grids) | a real research field called **interpretability** |

### Your next projects (each one adds ONE new idea)

| # | Project | New idea it teaches |
|---|---|---|
| 1 | **Sort** 8 digits (in `train.py`, change `y = x[:, ::-1]` to `y = np.sort(x, axis=1)`, and in `accuracy` change `correct = test_x[n][::-1]` to `correct = np.sort(test_x[n])`) | where to look now depends on *content*, not just position |
| 2 | **Add** two numbers | feed-forward doing real computing, and maybe 2 layers |
| 3 | **Name generator**: write new names letter by letter | causal mask + generating one token at a time (a mini ChatGPT!) |
| 4 | **Tiny GPT** trained on a book | multiple heads, multiple layers, LayerNorm, Adam: a real language model |

Use the **Phase 19 recipe** and the **Phase 20 checklist** for each one. Start with project 1. It's a two-line
change to `train.py`. Predict what will happen before you run it!

### Where to learn more
- **3Blue1Brown**, "Neural Networks" series on YouTube: beautiful animations of gradient descent, backprop,
  attention and transformers. Great to watch after this book.
- **Andrej Karpathy**, "Neural Networks: Zero to Hero" on YouTube: builds a tiny autograd engine, then a name
  generator, then GPT, step by step. It's the natural next step after projects 3 and 4.
- **"The Illustrated Transformer"** by Jay Alammar: a blog post full of diagrams.
- **"Attention Is All You Need"** (2017): the original transformer paper. After this book you can read it,
  and you'll recognize every equation.

### The one thing to remember

> A model is a pile of knobs. Training is **guess → measure → blame → nudge**, repeated.
> Attention is **question → name tag → package**.
> Everything else is details, and now you know the details too.

---

## Cheat sheet

```
x       = E[digits] + P                     what + where                  (Phases 3–4)
Q,K,V   = x·Wq, x·Wk, x·Wv                  question, name tag, package   (Phase 6)
a       = softmax(Q·Kᵀ / √D)                who looks at whom             (Phases 5–6)
h       = x + a·V                           grab + keep your notes        (Phase 7)
logits  = h·Wo;  probs = softmax(logits)    score each digit              (Phase 7)
loss    = −average ln(p[correct])           how wrong: 2.3 random, 0 perfect (Phase 9)
grads   = backprop (blame, backwards)       chain rule                    (Phase 11)
w       = w − lr · grad                     the leash tug                 (Phase 10)
repeat ~200 times.                                                        (Phase 14)
```

## Word list

| Word | Plain meaning |
|---|---|
| **token** | an ID number for a symbol (digit 7 → token 7) |
| **vocabulary** | all possible tokens (here: 0–9) |
| **vector** | a list of numbers |
| **matrix** | a grid of numbers. Works as a converter or a lookup table |
| **dot product** | multiply pairs and add. Measures similarity |
| **embedding (E)** | a table giving each token a 16-number description |
| **position embedding (P)** | a table giving each seat a 16-number badge |
| **query / key / value** | question / name tag / package |
| **attention** | each seat mixes the others' packages, weighted by how well name tags match its question |
| **softmax** | turns scores into percentages that add up to 100% |
| **logits** | raw scores before softmax |
| **residual** | add the new info to the old instead of replacing it |
| **forward pass** | the machine making a guess |
| **loss** | a score for how wrong the guess was (lower = better) |
| **gradient** | which way, and how much, a knob should turn to reduce the loss |
| **backpropagation** | passing the blame backwards to get every knob's gradient |
| **learning rate** | step size for each nudge |
| **parameters / weights** | the knobs (1216 here) |
| **batch** | a pile of examples handled together |
| **step** | one round of guess → loss → blame → nudge |
| **training** | repeating steps until the machine gets it right |
| **overfitting** | memorizing the practice examples instead of learning the rule |
| **causal mask** | a rule that stops each token from looking at later tokens (needed for writing text) |
| **PyTorch** | the Python library real AI labs use to build and train models |
| **autograd** | PyTorch working out all the gradients automatically (`loss.backward()`) |
| **interpretability** | the science of figuring out what a trained model learned inside |
