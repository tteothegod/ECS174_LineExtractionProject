import argparse
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
from data import RESOLUTIONS, load_pair, load_splits


def _read_prediction(method, image_id, resolution, outputs_dir, expected_shape):
    safe_id = image_id.replace("/", "_")
    path = os.path.join(outputs_dir, method, resolution, safe_id + ".png")
    prediction = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if prediction is None:
        raise FileNotFoundError(
            "Missing %s prediction for %s at %s. Run evaluate.py for both "
            "methods at resolution %s with --save-n large enough to include "
            "this image." % (method, image_id, path, resolution)
        )
    if prediction.shape != expected_shape:
        raise ValueError(
            "%s prediction for %s has shape %s; expected %s."
            % (method, image_id, prediction.shape, expected_shape)
        )
    return prediction.astype(np.float32) / 255.0


def generate_report_figure(
    image_id,
    resolution="full",
    outputs_dir="outputs",
    figures_dir="figures",
    data_root=None,
):
    """
    Save a Color | Canny | U-Net | True Sketch comparison for one image.
    """
    if resolution not in RESOLUTIONS:
        raise ValueError(
            "Unknown resolution %r. Choose one of: %s."
            % (resolution, ", ".join(RESOLUTIONS))
        )

    color, true_mask = load_pair(image_id, data_root)
    expected_shape = color.shape[:2]
    canny_mask = _read_prediction(
        "canny", image_id, resolution, outputs_dir, expected_shape
    )
    unet_mask = _read_prediction(
        "unet", image_id, resolution, outputs_dir, expected_shape
    )

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    axes[0].imshow(color)
    axes[0].set_title("Color Input")
    axes[0].axis("off")

    axes[1].imshow(canny_mask, cmap='gray')
    axes[1].set_title("Canny Baseline")
    axes[1].axis("off")

    axes[2].imshow(unet_mask, cmap='gray')
    axes[2].set_title("U-Net Prediction")
    axes[2].axis("off")

    axes[3].imshow(1 - true_mask, cmap="gray", vmin=0, vmax=1)
    axes[3].set_title("True Sketch")
    axes[3].axis("off")

    plt.tight_layout()
    os.makedirs(figures_dir, exist_ok=True)
    safe_id = image_id.replace("/", "_")
    out_path = os.path.join(figures_dir, "%s_%s.png" % (resolution, safe_id))
    try:
        fig.savefig(out_path, bbox_inches="tight", dpi=150)
    finally:
        plt.close(fig)
    return out_path


def _positive_int(value):
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def main():
    parser = argparse.ArgumentParser(
        description="Create comparison figures from evaluate.py prediction PNGs."
    )
    parser.add_argument(
        "--resolution", choices=RESOLUTIONS, default="full",
        help="prediction resolution (default: full)",
    )
    parser.add_argument(
        "--split", choices=("train", "val", "test"), default="test",
        help="split to take default image IDs from (default: test)",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--ids", nargs="+",
        help="explicit image IDs that have saved predictions for both methods",
    )
    selection.add_argument(
        "--count", type=_positive_int, default=1,
        help="number of initial IDs from the selected split (default: 1)",
    )
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--figures-dir", default="figures")
    parser.add_argument("--data-root", default=None)
    args = parser.parse_args()

    if args.ids:
        image_ids = args.ids
    else:
        image_ids = load_splits()[args.split][:args.count]
    if not image_ids:
        parser.error("the selected split contains no image IDs")

    for image_id in image_ids:
        path = generate_report_figure(
            image_id,
            args.resolution,
            outputs_dir=args.outputs_dir,
            figures_dir=args.figures_dir,
            data_root=args.data_root,
        )
        print("Saved %s" % path)


if __name__ == "__main__":
    main()