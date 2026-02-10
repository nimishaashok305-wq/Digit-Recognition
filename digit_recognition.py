"""Simple digit recognition GUI using sklearn digits templates.

This file preserves the original block/draw behavior but with cleaner
structure and normalized templates for reliable predictions.
"""

import sys
from typing import Dict

import numpy as np

try:
    from sklearn.datasets import load_digits
except Exception:  # pragma: no cover - runtime environment
    raise RuntimeError("scikit-learn is required: install with 'pip install scikit-learn'")

import tkinter as tk


# -----------------------------
# Load digits (8x8) and templates
# -----------------------------
digits = load_digits()
X = digits.data.astype(float) / 16.0
y = digits.target

templates: Dict[int, np.ndarray] = {}
for d in range(10):
    vals = X[y == d]
    templates[d] = np.mean(vals, axis=0)

# normalize templates for cosine similarity
for d in templates:
    norm = np.linalg.norm(templates[d])
    if norm > 0:
        templates[d] = templates[d] / norm


# -----------------------------
# GUI (procedural, similar to original)
# -----------------------------
root = tk.Tk()
root.title("Digit Recognition using Linear Algebra")

SIZE = 240
GRID = 8
CELL = SIZE // GRID

canvas = tk.Canvas(root, width=SIZE, height=SIZE, bg="white")
canvas.pack()

label = tk.Label(root, text="Draw a digit", font=("Arial", 14))
label.pack()

image = np.zeros((GRID, GRID), dtype=float)


def draw(event):
    x, y = event.x, event.y
    # draw a small oval to mimic pen strokes (like original)
    canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill="black")
    r = int(y // CELL)
    c = int(x // CELL)
    # mark a small neighborhood so strokes map to the 8x8 grid
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            rr = r + dr
            cc = c + dc
            if 0 <= rr < GRID and 0 <= cc < GRID:
                image[rr, cc] = 1.0


canvas.bind("<B1-Motion>", draw)
canvas.bind("<Button-1>", draw)


def predict():
    v = image.reshape(-1).astype(float)
    n = np.linalg.norm(v)
    if n == 0:
        label.config(text="Draw a digit")
        return
    v = v / n

    best = None
    best_score = -float("inf")
    for d, t in templates.items():
        score = float(np.dot(v, t))
        if score > best_score:
            best_score = score
            best = d

    label.config(text=f"Predicted Digit: {best}")


def clear():
    canvas.delete("all")
    image.fill(0)
    label.config(text="Draw a digit")


tk.Button(root, text="Predict", command=predict).pack(side="left", padx=20)
tk.Button(root, text="Clear", command=clear).pack(side="right", padx=20)


if __name__ == "__main__":
    root.mainloop()
