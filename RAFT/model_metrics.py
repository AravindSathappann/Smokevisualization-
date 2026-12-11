
import numpy as np

# calculates normalized and un-normalized EPE between predicted and ground_truth velocity fields
# divides mean EPE by mean gt velocity
# expects (2, H, W) shape for inputs
# RETURNS a TUPLE w/ these values::
#   - un-normalized EPE
#   - Avg un-normalized EPE
#   - Avg gt velocity magnitude
#   - Normalized EPE

class Model_Metric:
    def __init__(self, pred = None, gt = None, name = ""):
        self.name = name
        self.aggregate_count = 0
        self.mean_epe_sum = 0.0
        self.mean_gt_velocity_sum = 0.0
        self.normalized_epe_sum = 0.0

        self.low_epes_sum = 0.0
        self.mid_epes_sum = 0.0
        self.high_epes_sum = 0.0

        self.low_count = 0
        self.mid_count = 0
        self.high_count = 0
        
        self.normalized_epe_count = 0
        self.nrmse_count = 0
        self.std_ratio_count = 0

        self.rmse_sum = 0.0
        self.nrmse_sum = 0.0

        self.std_pred_sum = 0.0
        self.std_gt_sum = 0.0
        self.std_ratio_sum = 0.0
        if pred is not None and gt is not None:
            self.update(pred, gt)
    def update(self, pred, gt):
        #calculate metrics
        self.aggregate_count += 1

        epe, mean_epe, mean_gt_velocity, normalized_epe, low_epes, mid_epes, high_epes = get_normalized_epe_avg_gt(pred, gt)
        rmse, nrmse, _ = get_rmse(pred, gt)
        std_pred, std_gt, std_ratio = get_std_deviation_ratio(pred, gt)

        self.mean_epe_sum += mean_epe
        self.mean_gt_velocity_sum += mean_gt_velocity
        if np.isfinite(normalized_epe):
            self.normalized_epe_count +=1
            self.normalized_epe_sum += normalized_epe

        #Motion-based EPE: average only over images containing that motion category
        if low_epes.size > 0:
            self.low_epes_sum += low_epes.mean()
            self.low_count += 1

        if mid_epes.size > 0:
            self.mid_epes_sum += mid_epes.mean()
            self.mid_count += 1

        if high_epes.size > 0:
            self.high_epes_sum += high_epes.mean()
            self.high_count += 1

        self.rmse_sum += rmse
        if np.isfinite(nrmse):
            self.nrmse_count += 1
            self.nrmse_sum += nrmse

        self.std_pred_sum += std_pred
        self.std_gt_sum += std_gt
        
        if np.isfinite(std_ratio):
            self.std_ratio_count += 1
            self.std_ratio_sum += std_ratio
        
        
        
    def __str__(self):

        if self.aggregate_count == 0:
            return f"{self.name}: No images accumulated."

        n = self.aggregate_count

        mean_epe = self.mean_epe_sum / n
        mean_gt_velocity = self.mean_gt_velocity_sum / n

        low_epe = self.low_epes_sum / self.low_count if self.low_count else np.nan
        mid_epe = self.mid_epes_sum / self.mid_count if self.mid_count else np.nan
        high_epe = self.high_epes_sum / self.high_count if self.high_count else np.nan

        rmse = self.rmse_sum / n

        std_pred = self.std_pred_sum / n
        std_gt = self.std_gt_sum / n
        
        normalized_epe = (
            self.normalized_epe_sum / self.normalized_epe_count
            if self.normalized_epe_count else np.nan
        )

        nrmse = (
            self.nrmse_sum / self.nrmse_count
            if self.nrmse_count else np.nan
        )

        std_ratio = (
            self.std_ratio_sum / self.std_ratio_count
            if self.std_ratio_count else np.nan
        )

        return (
            f"\n{'=' * 55}\n"
            f" {self.name} Evaluation Metrics\n"
            f"{'=' * 55}\n"

            f"DATASET\n"
            f"  Images evaluated: {n:,}\n\n"

            f"OVERALL EPE\n"
            f"  Mean EPE:         {mean_epe:.4f}\n\n"

            f"MOTION-BASED EPE\n"
            f"  Low:              {low_epe:.4f} ({self.low_count}/{n} images)\n"
            f"  Mid:              {mid_epe:.4f} ({self.mid_count}/{n} images)\n"
            f"  High:             {high_epe:.4f} ({self.high_count}/{n} images)\n\n"

            f"RMSE\n"
            f"  RMSE:             {rmse:.4f}\n"
            f"  NRMSE:            {nrmse:.4f}\n\n"

            f"FLOW STATISTICS\n"
            f"  Mean GT velocity: {mean_gt_velocity:.4f}\n"
            f"  Predicted std:    {std_pred:.4f}\n"
            f"  Ground truth std: {std_gt:.4f}\n"
            f"  Std ratio:        {std_ratio:.4f}\n\n"

            f"NORMALIZED EPE\n"
            f"  Normalized EPE:   {normalized_epe:.4f} "
            f"({normalized_epe * 100:.2f}%)\n"
            f"{'=' * 55}"
        )
        
    def to_dict(self):
        n = self.aggregate_count

        if n == 0:
            return {}

        return {
            "images": n,
            "mean_epe": self.mean_epe_sum / n,
            "mean_gt_velocity": self.mean_gt_velocity_sum / n,
            "normalized_epe": (
                self.normalized_epe_sum / self.normalized_epe_count
                if self.normalized_epe_count else np.nan
            ),
            "low_epe": self.low_epes_sum / self.low_count if self.low_count else np.nan,
            "mid_epe": self.mid_epes_sum / self.mid_count if self.mid_count else np.nan,
            "high_epe": self.high_epes_sum / self.high_count if self.high_count else np.nan,
            "rmse": self.rmse_sum / n,
            "nrmse": self.nrmse_sum / self.nrmse_count if self.nrmse_count else np.nan,
            "std_pred": self.std_pred_sum / n,
            "std_gt": self.std_gt_sum / n,
            "std_ratio": self.std_ratio_sum / self.std_ratio_count if self.std_ratio_count else np.nan,
        }
            

def get_normalized_epe_avg_gt(predicted, ground_truth):
    if predicted.shape != ground_truth.shape:           # arrays must have same dimensions
        raise ValueError("normalize_epe_avg_gt: Ground truth and predicted dimensions must match.")
    if predicted.ndim != 3 or predicted.shape[0] != 2:  # arrays must have correct dimensions
        raise ValueError(f"normalize_epe_avg_gt: Expected (2, H, W) shape, got {predicted.shape}")

    # EPE at each pixel (sqrt of difference between predicted and ground truth)
    # axis=0 selects for (x, y) velocitities
    epe = np.linalg.norm(predicted - ground_truth, axis=0)

    gt_magnitude = np.linalg.norm(ground_truth, axis=0)

    # keep valid pixels
    valid = np.isfinite(predicted).all(axis=0) & np.isfinite(ground_truth).all(axis=0)

    if not np.any(valid):
        raise ValueError("No valid pixels available for EPE calculation.")

    # find mean EPE and mean GT-velocity values
    mean_epe = epe[valid].mean()
    mean_gt_velocity = gt_magnitude[valid].mean()
    
    low_epe = epe[valid & (gt_magnitude < 1)]
    medium_epe = epe[valid & (gt_magnitude >= 1) & (gt_magnitude < 5)]
    high_epe = epe[valid & (gt_magnitude >= 5)]

    # normalize EPE
    normalized_epe = np.nan
    if not np.isclose(mean_gt_velocity, 0.0):
        normalized_epe = mean_epe / mean_gt_velocity

    return epe[valid], mean_epe, mean_gt_velocity, normalized_epe, low_epe, medium_epe, high_epe

def get_rmse(predicted, ground_truth):
    if predicted.shape != ground_truth.shape:           # arrays must have same dimensions
        raise ValueError("normalize_epe_avg_gt: Ground truth and predicted dimensions must match.")
    if predicted.ndim != 3 or predicted.shape[0] != 2:  # arrays must have correct dimensions
        raise ValueError(f"normalize_epe_avg_gt: Expected (2, H, W) shape, got {predicted.shape}")

    valid = np.isfinite(ground_truth).all(axis=0) & np.isfinite(predicted).all(axis=0)
    if not np.any(valid):
        raise ValueError("No valid pixels available for rmse calculation.")
    gt_magnitude = np.linalg.norm(ground_truth, axis=0)
    error = ground_truth[:, valid] - predicted[:, valid]
    rmse = np.sqrt(np.mean(error ** 2))
    mean_gt_megnitude = gt_magnitude[valid].mean()
    #normalized by avg gt velocity
    nrmse = np.nan
    if not np.isclose(mean_gt_megnitude, 0):
        nrmse = rmse / mean_gt_megnitude
    return rmse, nrmse, mean_gt_megnitude

def get_std_deviation_ratio(predicted, ground_truth):
    if predicted.shape != ground_truth.shape:           # arrays must have same dimensions
        raise ValueError("normalize_epe_avg_gt: Ground truth and predicted dimensions must match.")
    if predicted.ndim != 3 or predicted.shape[0] != 2:  # arrays must have correct dimensions
        raise ValueError(f"normalize_epe_avg_gt: Expected (2, H, W) shape, got {predicted.shape}")
    valid = np.isfinite(ground_truth).all(axis=0) & np.isfinite(predicted).all(axis=0)
    if not np.any(valid):
        raise ValueError("No valid pixels available for std calculation.")
    std_pred = np.std(predicted[:, valid])
    std_gt = np.std(ground_truth[:, valid])
    std_ratio = np.nan
    if not np.isclose(std_gt, 0.0):
        std_ratio = std_pred/std_gt 
    return std_pred, std_gt, std_ratio