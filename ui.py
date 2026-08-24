"""Simple desktop drawing UI.

Run with ``python ui.py``. Tkinter is part of most Python installations, but
on Linux it may need the OS package ``python3-tk``.
"""
from __future__ import annotations

from pathlib import Path

try:  # Tkinter is an OS-level dependency and is absent from some headless Python builds.
    import tkinter as tk
    from tkinter import filedialog, messagebox
except ImportError:  # Keep the module importable so setup tools can report the issue cleanly.
    tk = None
    filedialog = messagebox = None

from PIL import Image, ImageDraw

from main import DEFAULT_MODEL_PATH, DigitRecognitionModel, preprocess_array


class DigitApp(tk.Tk if tk is not None else object):
    """A deliberately small, dependency-light canvas for one digit at a time."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH):
        if tk is None:
            raise RuntimeError("Tkinter is not installed. Install python3-tk, then run python ui.py again.")
        super().__init__()
        self.title("Handwritten Digit Recognition")
        self.resizable(False, False)
        self.model = DigitRecognitionModel(model_path)
        self.canvas_size = 280
        self.brush_size = 18
        self.canvas = tk.Canvas(self, width=self.canvas_size, height=self.canvas_size,
                                bg="black", highlightthickness=0)
        self.canvas.grid(row=0, column=0, columnspan=3, padx=16, pady=(16, 8))
        self.canvas.bind("<B1-Motion>", self._draw)
        self.canvas.bind("<Button-1>", self._draw)
        self.image = Image.new("L", (self.canvas_size, self.canvas_size), 0)
        self.drawer = ImageDraw.Draw(self.image)

        self.result = tk.StringVar(value="Draw a digit, then click Predict")
        tk.Label(self, textvariable=self.result, font=("Arial", 14), pady=8).grid(row=1, column=0, columnspan=3)
        tk.Button(self, text="Clear", width=12, command=self.clear).grid(row=2, column=0, padx=4, pady=(0, 16))
        tk.Button(self, text="Predict", width=12, command=self.predict).grid(row=2, column=1, padx=4, pady=(0, 16))
        tk.Button(self, text="Open image", width=12, command=self.open_image).grid(row=2, column=2, padx=4, pady=(0, 16))

    def _draw(self, event):
        r = self.brush_size // 2
        self.drawer.ellipse((event.x-r, event.y-r, event.x+r, event.y+r), fill=255)
        self.canvas.create_oval(event.x-r, event.y-r, event.x+r, event.y+r, fill="white", outline="white")

    def clear(self):
        self.image = Image.new("L", (self.canvas_size, self.canvas_size), 0)
        self.drawer = ImageDraw.Draw(self.image)
        self.canvas.delete("all")
        self.result.set("Draw a digit, then click Predict")

    def predict(self):
        try:
            digit, confidence = self.model.predict_digit(self.image)
            self.result.set(f"Prediction: {digit}   |   Confidence: {confidence:.1%}")
        except Exception as exc:
            messagebox.showerror("Prediction unavailable", str(exc))

    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")])
        if not path:
            return
        try:
            digit, confidence = self.model.predict_digit(preprocess_array(path))
            self.result.set(f"Prediction: {digit}   |   Confidence: {confidence:.1%}")
        except Exception as exc:
            messagebox.showerror("Could not open image", str(exc))


def main():
    app = DigitApp()
    app.mainloop()


if __name__ == "__main__":
    main()
