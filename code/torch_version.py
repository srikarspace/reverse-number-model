"""
torch_version.py — the SAME model, written in PyTorch (the library real AI labs use).

Your NumPy code did everything by hand. PyTorch does the backward pass for you ("autograd").
This file proves they're the same thing:
  1. load YOUR trained NumPy knobs into the PyTorch model -> identical predictions
  2. compare PyTorch's automatic gradients with YOUR hand-written ones -> identical
  3. train a fresh PyTorch model from scratch -> same "aha" curve

Run (PyTorch is optional, so it isn't in pyproject.toml):
    uv run --no-project --python 3.12 --with torch --with numpy torch_version.py
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import model as M   # your NumPy model, for comparison

V, T, D = 10, 8, 16


class ReverseTransformer(nn.Module):
    """A "class" bundles knobs (made in __init__) with the guess function (forward). PyTorch's style."""
    def __init__(self):
        super().__init__()
        s = 1 / D ** 0.5
        self.E  = nn.Parameter(torch.randn(V, D) * s)   # token table        (Phase 3)
        self.P  = nn.Parameter(torch.randn(T, D) * s)   # seat badges        (Phase 4)
        self.Wq = nn.Parameter(torch.randn(D, D) * s)   # questions          (Phase 6)
        self.Wk = nn.Parameter(torch.randn(D, D) * s)   # name tags
        self.Wv = nn.Parameter(torch.randn(D, D) * s)   # packages
        self.Wo = nn.Parameter(torch.randn(D, V) * s)   # translator         (Phase 7)

    def forward(self, tokens):                          # the same 7 lines as model.py
        x = self.E[tokens] + self.P
        q, k, v = x @ self.Wq, x @ self.Wk, x @ self.Wv
        a = torch.softmax(q @ k.transpose(1, 2) / D ** 0.5, dim=-1)
        h = x + a @ v
        return h @ self.Wo


def loss_fn(logits, targets):
    # cross_entropy = softmax + (-ln p[correct]) + average, all in one (Phase 9)
    return F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))


# ---------- 1. same knobs -> same answers ----------
np_params = M.load("weights.npz")
tm = ReverseTransformer()
with torch.no_grad():
    for name in np_params:
        getattr(tm, name).copy_(torch.tensor(np_params[name], dtype=torch.float32))
x = np.array([4, 7, 4, 9, 6, 3, 5, 8])
np_logits, _ = M.forward(np_params, x)                       # your model: one example
t_logits = tm(torch.tensor(x[None])).detach().numpy()[0]    # PyTorch wants a batch, so add one
print("1. your trained knobs inside PyTorch")
print("   NumPy prediction  :", M.to_text(np.argmax(np_logits, axis=1)))
print("   PyTorch prediction:", M.to_text(np.argmax(t_logits, axis=1)))
print(f"   biggest logit difference: {np.abs(np_logits - t_logits).max():.1e}")

# ---------- 2. autograd == your hand-written backward ----------
rng = np.random.default_rng(1)
p0 = M.init_params(seed=0)
xb = rng.integers(0, 10, (4, T)); yb = xb[:, ::-1].copy()
np_loss, np_grads = M.batch_loss_and_grads(p0, xb, yb)
tm2 = ReverseTransformer().double()
with torch.no_grad():
    for name in p0:
        getattr(tm2, name).copy_(torch.tensor(p0[name]))
loss = loss_fn(tm2(torch.tensor(xb)), torch.tensor(yb))
loss.backward()                                       # <- ONE line replaces your whole backward pass
print("\n2. PyTorch autograd vs your hand-written gradients")
print(f"   loss: yours {np_loss:.6f}   PyTorch {loss.item():.6f}")
for name in p0:
    diff = np.abs(getattr(tm2, name).grad.numpy() - np_grads[name]).max()
    print(f"   {name:2s} biggest difference {diff:.1e}")

# ---------- 3. train from scratch the PyTorch way ----------
print("\n3. training a fresh PyTorch model")
torch.manual_seed(0)
model = ReverseTransformer()
opt = torch.optim.SGD(model.parameters(), lr=0.5)    # the "nudge" step (Phase 10)
gen = torch.Generator().manual_seed(100)
test_x = torch.randint(0, 10, (1000, T), generator=gen); test_y = test_x.flip(1)
for step in range(1, 601):
    xb = torch.randint(0, 10, (32, T), generator=gen); yb = xb.flip(1)
    loss = loss_fn(model(xb), yb)      # guess + loss
    opt.zero_grad()                    # clear old blame
    loss.backward()                    # blame (backprop)
    opt.step()                         # nudge
    if step == 1 or step % 100 == 0:
        with torch.no_grad():
            pred = model(test_x).argmax(-1)
        print(f"   step {step:4d}  loss {loss.item():.3f}  digit-acc {(pred == test_y).float().mean():6.1%}"
              f"  sequence-acc {(pred == test_y).all(1).float().mean():6.1%}")
