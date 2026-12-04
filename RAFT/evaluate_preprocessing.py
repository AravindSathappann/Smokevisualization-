"""Evaluate ScalarFlow smoke-image preprocessing against RAFT optical flow.

Place this file next to test_raft.py inside your RAFT folder.
Usage (from RAFT folder): py evaluate_preprocessing.py --dt 0.016667

The conversion to pixels/frame assumes velocity units are m/s, a 200 px/m
spatial scale, and that simulation velocity components follow image axes.
Validate these assumptions before interpreting the numerical EPE results.
"""

from pathlib import Path
import argparse
import csv
import traceback

import numpy as np
import torch
from torchvision.utils import flow_to_image
import matplotlib.pyplot as plt

from test_raft import SmokeRAFT


METHODS = ["original", "clahe", "gaussian", "clahe_gaussian", "normalize"]
FIELDS = ["frame", "method", "mean_epe", "median_epe", "p90_epe", "max_epe", "valid_pixels"]


def load_ground_truth(path, expected_hw, dt, pixels_per_meter, swap_components=False, flip_y=False):
    with np.load(path) as data:
        vx = np.asarray(data["vx"], dtype=np.float32)
        vy = np.asarray(data["vy"], dtype=np.float32)

    if vx.shape != expected_hw or vy.shape != expected_hw:
        raise ValueError(
            f"GT array sizes {vx.shape}, {vy.shape}; expected image (H,W) {expected_hw}. "
            "Verify your slice-export transposes."
        )

    if swap_components:
        vx, vy = vy, vx
    if flip_y:
        vy = -vy

    # Ground-truth velocity (m/s) -> displacement (pixels per frame).
    flow = np.stack((vx, vy), axis=0) * pixels_per_meter * dt
    return torch.from_numpy(flow.copy())  # [2, H, W]


def compute_metrics(pred, gt):
    pred = pred.detach().float().cpu()
    gt = gt.detach().float().cpu()
    if pred.shape != gt.shape:
        raise ValueError(f"Flow shapes disagree: prediction {pred.shape}, ground truth {gt.shape}")
    valid = torch.isfinite(gt).all(dim=0) & torch.isfinite(pred).all(dim=0)
    errors = torch.linalg.vector_norm(pred - gt, dim=0)[valid]
    if errors.numel() == 0:
        raise ValueError("No valid finite pixels for endpoint error")
    return {
        "mean_epe": float(errors.mean()),
        "median_epe": float(errors.median()),
        "p90_epe": float(torch.quantile(errors, 0.90)),
        "max_epe": float(errors.max()),
        "valid_pixels": int(errors.numel()),
    }


def write_summary(results, output):
    if not results:
        return
    means = {}
    for method in METHODS:
        values = [row["mean_epe"] for row in results if row["method"] == method]
        if values:
            means[method] = float(np.mean(values))

    # A method may have fewer frames if interrupted; mark that explicitly.
    baseline = means.get("original")
    file_path = output / "epe_summary.csv"
    with file_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "frames_evaluated", "mean_frame_epe_px", "improvement_pct_vs_original"])
        for method in METHODS:
            if method not in means:
                continue
            count = sum(row["method"] == method for row in results)
            improvement = (100 * (baseline - means[method]) / baseline
                           if baseline is not None and baseline != 0 else float("nan"))
            writer.writerow([method, count, f"{means[method]:.6f}", f"{improvement:.3f}"])
    print(f"Summary saved: {file_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Compare RAFT preprocessing on ScalarFlow images")
    # Script-relative paths work whether run from VS Code or PowerShell.
    script_dir = Path(__file__).resolve().parent
    parser.add_argument("--data-dir", default=str(script_dir.parent / "3D_to_2D_conversion"))
    parser.add_argument("--output", default=str(script_dir / "raft_results"))
    parser.add_argument("--dt", type=float, required=True, help="Seconds between consecutive frames")
    parser.add_argument("--pixels-per-meter", type=float, default=200.0)
    parser.add_argument("--start", type=int, default=102)
    parser.add_argument("--end", type=int, default=116, help="Last density frame, inclusive")
    parser.add_argument("--z", type=int, default=50)
    parser.add_argument("--swap-components", action="store_true")
    parser.add_argument("--flip-y", action="store_true")
    args = parser.parse_args()

    if args.dt <= 0 or args.pixels_per_meter <= 0:
        parser.error("--dt and --pixels-per-meter must be positive")
    if args.end <= args.start:
        parser.error("--end must be greater than --start")

    root = Path(args.data_dir).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)

    print(f"Input folder:  {root}", flush=True)
    print(f"Output folder: {output}", flush=True)
    print(f"Frames: {args.start}-{args.end}; Z: {args.z}; dt: {args.dt}", flush=True)

    # Validate ALL input files up front rather than silently doing zero work.
    pairs = []
    for i in range(args.start, args.end):
        img1 = root / "density_images" / f"density_{i:06d}_Z{args.z}.png"
        img2 = root / "density_images" / f"density_{i+1:06d}_Z{args.z}.png"
        gt_path = root / "velocity_slices" / f"velocity_{i:06d}_Z{args.z}.npz"
        for path in (img1, img2, gt_path):
            if not path.is_file():
                raise FileNotFoundError(f"Required input is missing: {path}")
        pairs.append((i, img1, img2, gt_path))
    print(f"Found {len(pairs)} consecutive image pairs. Loading RAFT...", flush=True)

    model = SmokeRAFT()
    results = []
    per_frame_path = output / "epe_per_frame.csv"
    with per_frame_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=FIELDS)
        writer.writeheader()
        csv_file.flush()

        try:
            for i, img1, img2, gt_path in pairs:
                for method in METHODS:
                    print(f"Evaluating frame {i:06d} | {method}...", flush=True)
                    destination = output / f"{i:06d}_{method}"
                    pred = model.calculate_from_images(img1, img2, destination, method)
                    gt = load_ground_truth(
                        gt_path, tuple(pred.shape[-2:]), args.dt, args.pixels_per_meter,
                        args.swap_components, args.flip_y
                    )
                    metrics = compute_metrics(pred, gt)
                    row = {"frame": i, "method": method, **metrics}
                    results.append(row)
                    writer.writerow(row)
                    csv_file.flush()  # Saves each result immediately, even if a later run fails.
                    print(f"  Mean EPE = {metrics['mean_epe']:.4f} pixels", flush=True)

                    if i == args.start and method == "original":
                        rgb = flow_to_image(torch.nan_to_num(gt)).permute(1, 2, 0).numpy()
                        plt.imsave(output / f"{i:06d}_truth.png", rgb)
        finally:
            # Also save a partial summary if the evaluation is interrupted.
            write_summary(results, output)

    print(f"\nCompleted {len(results)} evaluations.", flush=True)
    print(f"Per-frame metrics: {per_frame_path}", flush=True)
    print(f"Summary metrics:   {output / 'epe_summary.csv'}", flush=True)
    print("NOTE: EPE depends on the assumed velocity units, axes, and frame interval.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
