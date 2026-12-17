# Reverse Number Model

A tiny transformer (1216 knobs) that learns to reverse 8 digits: `12345678 → 87654321`.
Pure Python + NumPy, no AI libraries. Inspired by Dave's Garage "Attention 11" (PDP-11) video.

## Learn

Read **[learn.md](learn.md)**. It builds the model step by step: tokens, positions, attention,
softmax, loss, backprop, training. Pen-and-paper math plus code you write yourself.

## Run

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cd code
uv run train.py              # train (~3 s), saves weights.npz
uv run reverse.py 47496358   # -> 85369474
uv run look_inside.py        # see the attention pattern
```

## Layout

```
learn.md    the course
code/       finished, working scripts for every phase
my_code/    your own version, written while following learn.md
```
