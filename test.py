"""Enhanced digit recognition GUI with improved drawing and prediction.

Features:
- Smooth drawing with variable brush sizes
- Real-time prediction
- Better visualization with grid overlay
- Improved preprocessing for better accuracy
"""

import sys
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import ndimage

try:
    from sklearn.datasets import load_digits
    from sklearn.preprocessing import normalize
except ImportError:
    raise RuntimeError("Required packages missing. Install with: pip install scikit-learn scipy")

import tkinter as tk
from tkinter import ttk


class DigitRecognizer:
    """Handles digit template creation and prediction."""
    
    def __init__(self):
        """Load and prepare digit templates."""
        digits = load_digits()
        X = digits.data.astype(float) / 16.0
        y = digits.target
        
        # Create averaged templates for each digit
        self.templates: Dict[int, np.ndarray] = {}
        for digit in range(10):
            digit_samples = X[y == digit]
            self.templates[digit] = np.mean(digit_samples, axis=0)
        
        # Normalize templates for cosine similarity
        for digit in self.templates:
            norm = np.linalg.norm(self.templates[digit])
            if norm > 0:
                self.templates[digit] = self.templates[digit] / norm
    
    def predict(self, image: np.ndarray) -> Tuple[Optional[int], float]:
        """Predict digit using cosine similarity.
        
        Args:
            image: 8x8 grayscale image array
            
        Returns:
            Tuple of (predicted_digit, confidence_score)
        """
        # Flatten and normalize input
        vector = image.reshape(-1).astype(float)
        norm = np.linalg.norm(vector)
        
        if norm == 0:
            return None, 0.0
        
        vector = vector / norm
        
        # Find best match using cosine similarity
        best_digit = None
        best_score = -float("inf")
        
        for digit, template in self.templates.items():
            score = float(np.dot(vector, template))
            if score > best_score:
                best_score = score
                best_digit = digit
        
        return best_digit, best_score


class DrawingCanvas(tk.Canvas):
    """Enhanced canvas with smooth drawing capabilities."""
    
    def __init__(self, parent, size: int = 280, grid_size: int = 8, **kwargs):
        """Initialize drawing canvas.
        
        Args:
            parent: Parent widget
            size: Canvas size in pixels
            grid_size: Internal grid resolution (8x8 for sklearn digits)
        """
        super().__init__(parent, width=size, height=size, bg="white", 
                        highlightthickness=2, highlightbackground="gray", **kwargs)
        
        self.size = size
        self.grid_size = grid_size
        self.cell_size = size // grid_size
        self.brush_size = 3
        
        # Drawing state
        self.image = np.zeros((grid_size, grid_size), dtype=float)
        self.last_x = None
        self.last_y = None
        
        # Event bindings
        self.bind("<Button-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)
        
        # Draw grid overlay
        self._draw_grid()
    
    def _draw_grid(self):
        """Draw light grid lines for reference."""
        for i in range(1, self.grid_size):
            pos = i * self.cell_size
            self.create_line(pos, 0, pos, self.size, fill="#e0e0e0", tags="grid")
            self.create_line(0, pos, self.size, pos, fill="#e0e0e0", tags="grid")
    
    def _on_press(self, event):
        """Handle mouse press."""
        self.last_x = event.x
        self.last_y = event.y
        self._draw_point(event.x, event.y)
    
    def _on_drag(self, event):
        """Handle mouse drag for smooth drawing."""
        if self.last_x is not None and self.last_y is not None:
            # Draw line for smooth strokes
            self.create_line(self.last_x, self.last_y, event.x, event.y,
                           width=self.brush_size * 2, fill="black", 
                           capstyle=tk.ROUND, smooth=True, tags="drawing")
        
        self._draw_point(event.x, event.y)
        self.last_x = event.x
        self.last_y = event.y
    
    def _on_release(self, event):
        """Handle mouse release."""
        self.last_x = None
        self.last_y = None
    
    def _draw_point(self, x: int, y: int):
        """Draw point and update internal grid.
        
        Args:
            x, y: Canvas coordinates
        """
        # Draw on canvas
        self.create_oval(x - self.brush_size, y - self.brush_size,
                        x + self.brush_size, y + self.brush_size,
                        fill="black", outline="black", tags="drawing")
        
        # Update internal grid with anti-aliasing effect
        grid_x = x / self.cell_size
        grid_y = y / self.cell_size
        
        # Mark neighboring cells with falloff
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                gx = int(grid_x) + dx
                gy = int(grid_y) + dy
                
                if 0 <= gx < self.grid_size and 0 <= gy < self.grid_size:
                    # Calculate distance-based intensity
                    dist = np.sqrt((grid_x - gx) ** 2 + (grid_y - gy) ** 2)
                    intensity = max(0, 1 - dist / 2)
                    self.image[gy, gx] = min(1.0, self.image[gy, gx] + intensity * 0.5)
    
    def get_image(self) -> np.ndarray:
        """Get current drawing as 8x8 array.
        
        Returns:
            Preprocessed 8x8 image array
        """
        # Apply slight Gaussian blur for better recognition
        processed = ndimage.gaussian_filter(self.image, sigma=0.3)
        return processed
    
    def clear(self):
        """Clear the canvas."""
        self.delete("drawing")
        self.image.fill(0)
        self.last_x = None
        self.last_y = None


class DigitRecognitionApp:
    """Main application class."""
    
    def __init__(self, root: tk.Tk):
        """Initialize the application.
        
        Args:
            root: Tkinter root window
        """
        self.root = root
        self.root.title("Digit Recognition - Linear Algebra Demo")
        self.root.resizable(False, False)
        
        # Initialize recognizer
        self.recognizer = DigitRecognizer()
        self.auto_predict = tk.BooleanVar(value=True)
        
        # Build UI
        self._build_ui()
    
    def _build_ui(self):
        """Build the user interface."""
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Title
        title = ttk.Label(main_frame, text="Draw a Digit (0-9)", 
                         font=("Arial", 16, "bold"))
        title.grid(row=0, column=0, columnspan=2, pady=(0, 10))
        
        # Drawing canvas
        self.canvas = DrawingCanvas(main_frame, size=280, grid_size=8)
        self.canvas.grid(row=1, column=0, columnspan=2, pady=10)
        
        # Result display
        result_frame = ttk.LabelFrame(main_frame, text="Prediction", padding="10")
        result_frame.grid(row=2, column=0, columnspan=2, pady=10, sticky=(tk.W, tk.E))
        
        self.result_label = ttk.Label(result_frame, text="Draw something...", 
                                     font=("Arial", 24, "bold"), foreground="blue")
        self.result_label.pack()
        
        self.confidence_label = ttk.Label(result_frame, text="", 
                                         font=("Arial", 10))
        self.confidence_label.pack()
        
        # Controls
        control_frame = ttk.Frame(main_frame)
        control_frame.grid(row=3, column=0, columnspan=2, pady=10)
        
        ttk.Button(control_frame, text="Clear", 
                  command=self.clear).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="Predict", 
                  command=self.predict).pack(side=tk.LEFT, padx=5)
        
        # Auto-predict checkbox
        ttk.Checkbutton(control_frame, text="Auto-predict", 
                       variable=self.auto_predict).pack(side=tk.LEFT, padx=5)
        
        # Brush size control
        brush_frame = ttk.Frame(main_frame)
        brush_frame.grid(row=4, column=0, columnspan=2, pady=5)
        
        ttk.Label(brush_frame, text="Brush Size:").pack(side=tk.LEFT, padx=5)
        brush_scale = ttk.Scale(brush_frame, from_=1, to=5, orient=tk.HORIZONTAL,
                               command=self._update_brush_size)
        brush_scale.set(3)
        brush_scale.pack(side=tk.LEFT, padx=5)
        
        # Bind canvas updates to auto-predict
        self.canvas.bind("<ButtonRelease-1>", self._on_draw_complete)
        
        # Instructions
        info_text = "Draw with your mouse. Release to auto-predict or click Predict button."
        ttk.Label(main_frame, text=info_text, font=("Arial", 9), 
                 foreground="gray").grid(row=5, column=0, columnspan=2, pady=(10, 0))
    
    def _update_brush_size(self, value):
        """Update brush size from scale.
        
        Args:
            value: Scale value (string)
        """
        self.canvas.brush_size = int(float(value))
    
    def _on_draw_complete(self, event):
        """Handle draw completion for auto-predict.
        
        Args:
            event: Tkinter event
        """
        if self.auto_predict.get():
            self.root.after(100, self.predict)  # Small delay for smooth UX
    
    def predict(self):
        """Predict the drawn digit."""
        image = self.canvas.get_image()
        digit, confidence = self.recognizer.predict(image)
        
        if digit is None:
            self.result_label.config(text="Draw something...")
            self.confidence_label.config(text="")
        else:
            self.result_label.config(text=f"{digit}")
            self.confidence_label.config(
                text=f"Confidence: {confidence:.1%}"
            )
    
    def clear(self):
        """Clear the canvas and reset display."""
        self.canvas.clear()
        self.result_label.config(text="Draw something...")
        self.confidence_label.config(text="")
    
    def run(self):
        """Start the application."""
        self.root.mainloop()


def main():
    """Main entry point."""
    root = tk.Tk()
    app = DigitRecognitionApp(root)
    app.run()


if __name__ == "__main__":
    main()