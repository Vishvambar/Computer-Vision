"""Run beside the images folder. Requires NumPy, OpenCV and Matplotlib."""
import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def scale(x, center, spread):
    # A zero IQR can occur even if the image has a few different pixels.
    # In that case keep the centered values, using a divisor of one.
    if spread == 0:
        print(f"Zero spread at center {center:g}. Using divisor 1.")
        spread = 1.0
    return (x - np.float32(center)) / np.float32(spread)


def compare(x):
    # Pool all BGR channel values, just like the original inspection script.
    x = x.astype(np.float32, copy=False)
    p1, q1, median, q3, p99 = np.percentile(x, [1, 25, 50, 75, 99])
    iqr = q3 - q1
    print(f"Q1={q1:.4f}  median={median:.4f}  Q3={q3:.4f}  IQR={iqr:.4f}")
    return {
        "Unit scaling": x / 255.0,
        "Min–max": scale(x, x.min(), x.max() - x.min()),
        "Percentile": np.clip(scale(x, p1, p99 - p1), 0, 1),
        "IQR scaling": scale(x, median, iqr),
        "Z-score": scale(x, x.mean(dtype=np.float64), x.std(dtype=np.float64)),
    }


def preview(name, values):
    # Only these display copies are mapped to RGB intensities.
    # Use the same window before and after adding the white pixel.
    if name == "IQR scaling":
        values = (values + 1) / 2  # -1 to +1 IQR
    elif name == "Z-score":
        values = (values + 2) / 4  # -2 to +2 standard deviations
    return cv2.cvtColor(np.clip(values, 0, 1), cv2.COLOR_BGR2RGB)


def stats(label, x):
    print(f"{label:24} {x.min():9.4f} {x.max():9.4f} "
          f"{x.mean():9.4f} {x.std():9.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path,
                        default=Path(__file__).resolve().parent / "images/image.jpg")
    parser.add_argument("--no-show", action="store_true", help="Save without GUI")
    args = parser.parse_args()
    image = cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(f"Cannot load {args.image}")
    print("Shape, dtype, elements:", image.shape, image.dtype, image.size)
    print("First pixel (BGR):", image[0, 0], "Scaled:", image[0, 0] / 255.0)
    dark = image.astype(np.float32) / 255.0 * 80 + 20
    spot = dark.copy()
    spot[0, 0] = [255, 255, 255]
    print("\nDark image")
    before = compare(dark)
    print("Dark image with one white pixel")
    after = compare(spot)
    print(f"\n{'Input / method':24} {'Min':>9} {'Max':>9} {'Mean':>9} {'Std':>9}")
    stats("Original", image)
    stats("Original / 255", image / 255.0)
    stats("Dark", dark)
    stats("Dark with spot", spot)
    for name in before:
        stats(name + " before", before[name])
        stats(name + " after", after[name])

    fig, axes = plt.subplots(3, 5, figsize=(16, 9),
                             gridspec_kw={"height_ratios": [1, 1, 0.52]})
    fig.subplots_adjust(left=.083, right=.98, top=.84, bottom=.125,
                        hspace=.14, wspace=.16)
    ink = "#18344a"
    fig.text(.025, .946, "How much can one white pixel change?", fontsize=23,
             weight="bold", color=ink)
    fig.text(.026, .906, "Same dark input in every column. Compare each pair vertically. "
             "The number above each pair measures the change at all other pixels.",
             fontsize=12, color=ink)
    for y, label in zip([.71, .434, .19], ["Dark\ninput", "One white\npixel added", "Raw output\nfrequency"]):
        fig.text(.042, y, label, ha="center", va="center", weight="bold", color=ink)
    for col, name in enumerate(before):
        a, b = before[name], after[name]
        # Exclude the edited pixel's three channels. Express change relative
        # to the original output span so different scales are comparable.
        delta = np.abs(b - a).reshape(-1, 3)[1:]
        span = float(np.ptp(a))
        change = f"{100 * delta.mean() / span:.4f}%" if span and delta.size else "n/a"
        print(name, "mean absolute change elsewhere / initial span:", change)
        axes[0, col].set_title(name + "   " + change, fontsize=12, weight="bold",
                               color=ink, pad=9)
        for row, values in enumerate([a, b]):
            axes[row, col].imshow(preview(name, values))
            axes[row, col].axis("off")
        ax = axes[2, col]
        bounds = (0, 1) if col < 3 else (min(a.min(), b.min()), max(a.max(), b.max()))
        bins = np.histogram_bin_edges(a, bins=100, range=bounds)
        for values, color, style in [(a, "#087e82", "-"), (b, "#d35324", "--")]:
            counts, _ = np.histogram(values, bins=bins)
            ax.stairs(counts, bins, color=color, linestyle=style, linewidth=1.55)
        ax.set_xlim(bins[0], bins[-1])
        ax.set_yscale("symlog", linthresh=1)
        ax.set_yticks([])
        ax.tick_params(labelsize=9)
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.text(.035, .064, "Solid teal = before", color="#087e82", weight="bold")
    fig.text(.18, .064, "Dashed orange = after", color="#d35324", weight="bold")
    fig.text(.36, .064, "Histograms use raw BGR values and log-scaled counts. "
             "Percentile scaling clips at P1 and P99.", color=ink)
    fig.text(.035, .025, "Display only: IQR uses a fixed window of −1 to +1, "
             "Z-score uses −2 to +2. Percentages use the initial output range for each method.", color=ink)
    output = Path(__file__).resolve().parent / "outputs"
    output.mkdir(exist_ok=True)
    path = output / "normalization_comparison.png"
    fig.savefig(path, dpi=150)
    print("Saved", path)
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
