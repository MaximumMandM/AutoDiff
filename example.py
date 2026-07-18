
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from tensor import Tensor
from function import ReLU, CrossEntropyWithSoftmax
from optimizer import SGD
from module import Module, Linear

# -------------------------------
# Data utilities
# -------------------------------
def create_spiral_data(points_per_class: int, num_classes: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = np.zeros((points_per_class * num_classes, 2), dtype=np.float32)
    y = np.zeros(points_per_class * num_classes, dtype=np.uint8)
    for cls in range(num_classes):
        ix = slice(points_per_class * cls, points_per_class * (cls + 1))
        r = np.linspace(0.0, 1, points_per_class, dtype=np.float32)
        t = np.linspace(cls * 4, (cls + 1) * 4, points_per_class).astype(np.float32)
        t = t + rng.normal(0.0, 0.2, size=points_per_class).astype(np.float32)
        X[ix] = np.c_[r * np.sin(t), r * np.cos(t)]
        y[ix] = cls
    return X, y

def plot_data(X, y, title="Generated Spiral Dataset"):
    plt.figure(figsize=(8, 6))
    plt.scatter(X[:, 0], X[:, 1], c=y, s=40, cmap=plt.cm.Spectral, edgecolors="k", alpha=0.85)
    plt.title(title, fontsize=14)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.tight_layout()
    plt.show()

def plot_decision_boundary(model, X, y, title="Model Decision Boundary"):
    plt.figure(figsize=(10, 8))
    x_min, x_max = X[:, 0].min() - 0.1, X[:, 0].max() + 0.1
    y_min, y_max = X[:, 1].min() - 0.1, X[:, 1].max() + 0.1
    h = 0.01
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    Z = np.argmax(model.predict(Tensor(grid_points, requires_grad=False)), axis=1).reshape(xx.shape)
    plt.contourf(xx, yy, Z, cmap=plt.cm.Spectral, alpha=0.4)
    plt.scatter(X[:, 0], X[:, 1], c=y, s=40, cmap=plt.cm.Spectral, edgecolors="k")
    plt.title(title, fontsize=14)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.tight_layout()
    plt.show()

# -------------------------------
# Model
# -------------------------------
class MLP(Module):
    def __init__(self, num_features, num_classes, hidden=100):
        super().__init__()
        self.layer1 = Linear(num_features, hidden)
        self.layer2 = Linear(hidden, num_classes)

    def forward(self, X: Tensor):
        h = ReLU.apply(self.layer1(X))
        out = self.layer2(h)
        return out

    def predict(self, X):
        return self.forward(X).data

# -------------------------------
# Animation
# -------------------------------
def animate_decision_boundary(model, X, y, history, out_path: Path):
    """
    Creates and saves an animation of the decision boundary evolving over epochs.
    - Always saves to the provided absolute path (Windows-safe).
    - Prints the exact path so you can find it from Command Prompt.
    """
    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    epochs = sorted(history.keys())

    def update(frame):
        ax.clear()
        epoch = epochs[frame]
        model.set_parameters(history[epoch])

        x_min, x_max = X[:, 0].min() - 0.1, X[:, 0].max() + 0.1
        y_min, y_max = X[:, 1].min() - 0.1, X[:, 1].max() + 0.1
        h = 0.01
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
        grid_points = np.c_[xx.ravel(), yy.ravel()]
        Z = np.argmax(model.predict(Tensor(grid_points, requires_grad=False)), axis=1).reshape(xx.shape)

        ax.contourf(xx, yy, Z, cmap=plt.cm.Spectral, alpha=0.4)
        sc = ax.scatter(X[:, 0], X[:, 1], c=y, s=40, cmap=plt.cm.Spectral, edgecolors="k")
        ax.set_title(f"Decision Boundary at Epoch {epoch}", fontsize=14)
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        return ax.collections + [sc]

    ani = animation.FuncAnimation(fig, update, frames=len(epochs), interval=100, blit=False)

    try:
        print(f"\nSaving animation to: {out_path}")
        ani.save(str(out_path), writer="pillow", fps=10)
        print(f"Animation saved: {out_path}")
    except Exception as e:
        print(f"Failed to save GIF: {e}")
        print("If this is a missing writer issue, run: pip install pillow")
    finally:
        plt.close(fig)

# -------------------------------
# Training script
# -------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train a tiny MLP on a spiral dataset and save a GIF of the decision boundary.")
    parser.add_argument("--epochs", type=int, default=8000, help="Number of training epochs (default: 2000)")
    parser.add_argument("--points-per-class", type=int, default=100, help="Points per class for the spiral dataset")
    parser.add_argument("--classes", type=int, default=3, help="Number of classes in the spiral dataset")
    parser.add_argument("--hidden", type=int, default=100, help="Hidden layer size")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--gif", type=str, default="decision_boundary_evolution.gif", help="Output GIF filename (saved next to this script)")
    parser.add_argument("--snapshot-every", type=int, default=100, help="Save parameters to GIF every N epochs")
    parser.add_argument("--show-plots", action="store_true", help="Show dataset and final decision boundary plots")
    args = parser.parse_args()

    # Resolve output path relative to this script's directory (Windows-safe)
    script_dir = Path(__file__).resolve().parent
    out_path = script_dir / args.gif

    # Generate data
    X, y = create_spiral_data(args.points_per_class, args.classes, seed=args.seed)
    if args.show_plots:
        plot_data(X, y, title="Generated Spiral Dataset")

    model = MLP(num_features=2, num_classes=args.classes, hidden=args.hidden)
    optimizer = SGD(model.parameters(), lr=0.1)

    # Prepare tensors
    X_tensor = Tensor(X, requires_grad=False)
    y_one_hot = np.zeros((len(y), args.classes), dtype=np.float32)
    y_one_hot[np.arange(len(y)), y] = 1.0
    y_true = Tensor(y_one_hot, requires_grad=False)

    # Training loop
    parameter_history = {}
    EPOCHS = int(args.epochs)

    for epoch in range(EPOCHS + 1):
        optimizer.zero_grad()
        logits = model.forward(X_tensor)
        loss = CrossEntropyWithSoftmax.apply(logits, y_true)
        loss.backward()
        optimizer.step()

        if epoch % args.snapshot_every == 0 or epoch == EPOCHS:
            print(f"Epoch {epoch:4d}/{EPOCHS} | Loss: {loss.data.item():.4f}")
            parameter_history[epoch] = [p.data.copy() for p in model.parameters()]

    # Save GIF
    animate_decision_boundary(model, X, y, parameter_history, out_path=out_path)

    # Optional final plot
    if args.show_plots:
        plot_decision_boundary(model, X, y, title="Model Decision Boundary (Trained)")

if __name__ == "__main__":
    main()
