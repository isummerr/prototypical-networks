import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.manifold import TSNE

import torch

from protonets.data.miniimagenet import MINIIMAGENET_DEFAULT_ROOT


def parse_args():
    parser = argparse.ArgumentParser(description="Generate MiniImageNet training curves and t-SNE plots")
    parser.add_argument("--trace", type=str, required=True, help="Path to trace.txt")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory for plots")
    parser.add_argument("--data-root", type=str, default=MINIIMAGENET_DEFAULT_ROOT, help="MiniImageNet root")
    parser.add_argument("--split", type=str, default="test", choices=["train", "validation", "val", "test"])
    parser.add_argument("--classes", type=int, default=10, help="Number of classes for t-SNE")
    parser.add_argument("--images-per-class", type=int, default=20, help="Images per class for t-SNE")
    parser.add_argument("--seed", type=int, default=1234)
    return parser.parse_args()


def load_trace_segments(trace_path):
    segments = []
    current = []
    previous_epoch = None

    with open(trace_path, "r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            epoch = row["epoch"]

            if previous_epoch is not None and epoch <= previous_epoch and current:
                segments.append(current)
                current = []

            current.append(row)
            previous_epoch = epoch

    if current:
        segments.append(current)

    return segments


def plot_curves(rows, output_dir):
    epochs = [row["epoch"] for row in rows]
    train_loss = [row["train"]["loss"] for row in rows]
    val_loss = [row["val"]["loss"] for row in rows]
    train_acc = [row["train"]["acc"] for row in rows]
    val_acc = [row["val"]["acc"] for row in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].plot(epochs, train_loss, label="train", color="#1f77b4", linewidth=2)
    axes[0].plot(epochs, val_loss, label="val", color="#ff7f0e", linewidth=2)
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_acc, label="train", color="#1f77b4", linewidth=2)
    axes[1].plot(epochs, val_acc, label="val", color="#ff7f0e", linewidth=2)
    axes[1].set_title("Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    out_path = output_dir / "training_curves.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def resolve_split_dir(data_root, split):
    if split == "val":
        split = "validation"
    split_dir = Path(data_root) / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")
    return split_dir


def sample_embeddings(model, data_root, split, num_classes, images_per_class, seed):
    torch.manual_seed(seed)
    split_dir = resolve_split_dir(data_root, split)

    class_dirs = sorted([path for path in split_dir.iterdir() if path.is_dir()])[:num_classes]
    if len(class_dirs) < 2:
        raise ValueError("Need at least two classes for t-SNE")

    tensors = []
    labels = []
    class_names = []

    from PIL import Image
    from torchvision.transforms import ToTensor

    to_tensor = ToTensor()

    for class_index, class_dir in enumerate(class_dirs):
        image_paths = sorted(
            [path for path in class_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        )[:images_per_class]

        for image_path in image_paths:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                if image.size != (84, 84):
                    image = image.resize((84, 84))
                tensors.append(to_tensor(image))
                labels.append(class_index)

        class_names.append(class_dir.name)

    batch = torch.stack(tensors, dim=0)
    device = next(model.parameters()).device
    with torch.no_grad():
        embeddings = model.encoder(batch.to(device)).cpu().numpy()

    return embeddings, labels, class_names


def plot_tsne(embeddings, labels, class_names, output_dir):
    perplexity = min(30, max(5, len(embeddings) // 10))
    projection = TSNE(n_components=2, random_state=1234, init="pca", perplexity=perplexity).fit_transform(
        embeddings
    )

    colors = plt.cm.get_cmap("tab10", len(class_names))
    fig, ax = plt.subplots(figsize=(7, 6))

    for class_index, class_name in enumerate(class_names):
        xs = [projection[i, 0] for i, label in enumerate(labels) if label == class_index]
        ys = [projection[i, 1] for i, label in enumerate(labels) if label == class_index]
        ax.scatter(xs, ys, s=22, alpha=0.8, color=colors(class_index), label=class_name)

    ax.set_title("t-SNE of MiniImageNet Embeddings")
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.grid(True, alpha=0.2)

    handles = [
        Line2D([0], [0], marker="o", color="w", label=name, markerfacecolor=colors(i), markersize=7)
        for i, name in enumerate(class_names)
    ]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)

    fig.tight_layout()
    out_path = output_dir / "tsne_embeddings.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    segments = load_trace_segments(args.trace)
    rows = max(segments, key=len)
    curves_path = plot_curves(rows, output_dir)

    model = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.eval()
    embeddings, labels, class_names = sample_embeddings(
        model=model,
        data_root=args.data_root,
        split=args.split,
        num_classes=args.classes,
        images_per_class=args.images_per_class,
        seed=args.seed,
    )
    tsne_path = plot_tsne(embeddings, labels, class_names, output_dir)

    summary = {
        "trace_segments": len(segments),
        "plotted_segment_length": len(rows),
        "curve_plot": str(curves_path),
        "tsne_plot": str(tsne_path),
        "tsne_classes": class_names,
    }
    with open(output_dir / "report_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
