import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import h5py

from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
from torchvision.utils import flow_to_image

SCALE = 4
NUM_FLOW_UPDATES = 32


def preprocess_smoke_image(img, method="original"):
    if method == "original":
        return img.copy()

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if method in ("clahe", "clahe_gaussian"):
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        gray = clahe.apply(gray)

    if method in ("gaussian", "clahe_gaussian"):
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

    if method == "normalize":
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

    if method not in ("clahe", "gaussian", "clahe_gaussian", "normalize"):
        raise ValueError(f"Unknown preprocessing method: {method}")

    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def upscale(img, scale):
    return F.interpolate(
        img,
        scale_factor=scale,
        mode="bilinear",
        align_corners=False
    )


def downscale(flow, scale):
    return F.avg_pool2d(
        flow,
        kernel_size=scale,
        stride=scale
    ) / scale

def pad_images(img1, img2):
    _, _, h, w = img1.shape

    min_h = max(128, h)
    min_w = max(128, w)

    pad_h = (8 - min_h % 8) % 8 + (min_h - h)
    pad_w = (8 - min_w % 8) % 8 + (min_w - w)

    return (
        F.pad(img1, (0, pad_w, 0, pad_h), mode="replicate"),
        F.pad(img2, (0, pad_w, 0, pad_h), mode="replicate"),
        h,
        w
    )


class SmokeRAFT:
    def __init__(self, scale=SCALE, num_flow_updates=NUM_FLOW_UPDATES, model = None):
        if not isinstance(scale, int) or scale < 1:
            raise ValueError("Scale must be a positive integer.")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.scale = scale
        self.num_flow_updates = num_flow_updates
        self.model_name = model

        self.weights = Raft_Large_Weights.DEFAULT
        self.transforms = self.weights.transforms()
        self.model = raft_large(weights=Raft_Large_Weights.DEFAULT)
        
        if self.model_name:
            checkpoint = torch.load(
            f"models/{model}",
            map_location=self.device,
            weights_only=True)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            
        self.model = self.model.to(self.device)
        self.model.eval()


        print("RAFT device:", self.device)
        print("Upscaling factor:", self.scale)
        print("Flow updates:", self.num_flow_updates)

    @torch.inference_mode()
    def calculate_from_images(
        self, img1_path, img2_path,
        destination=None, method="original"
    ):
        print("Reading images!")

        img1 = cv2.imread(str(img1_path), cv2.IMREAD_COLOR)
        img2 = cv2.imread(str(img2_path), cv2.IMREAD_COLOR)

        if img1 is None or img2 is None:
            raise FileNotFoundError(
                f"Could not read images: {img1_path}, {img2_path}"
            )

        if img1.shape != img2.shape:
            raise ValueError(
                f"Images have different sizes: {img1.shape} vs {img2.shape}"
            )

        print("Preprocessing method:", method)

        img1 = preprocess_smoke_image(img1, method)
        img2 = preprocess_smoke_image(img2, method)

        # OpenCV loads images as BGR.
        # RAFT expects RGB.
        img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
        img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)

        # Convert NumPy arrays to PyTorch tensors
        img1 = torch.from_numpy(img1.copy()).permute(2, 0, 1)
        img2 = torch.from_numpy(img2.copy()).permute(2, 0, 1)

        # Add batch dimension
        img1 = img1.unsqueeze(0)
        img2 = img2.unsqueeze(0)

        print("Original size:", img1.shape)

        img1, img2 = self.transforms(img1, img2)

        img1 = upscale(img1, self.scale)
        img2 = upscale(img2, self.scale)

        print("Upscaled size:", img1.shape)

        img1, img2, h, w = pad_images(img1, img2)

        print("Padded size:", img1.shape)
        print("Predicting!")

        flow_predictions = self.model(
            img1.to(self.device),
            img2.to(self.device),
            num_flow_updates=self.num_flow_updates
        )

        flow = flow_predictions[-1]

        # Remove padding
        flow = flow[:, :, :h, :w]

        # Return flow to its original resolution and magnitude
        flow = downscale(flow, self.scale)

        pred = flow[0].detach().cpu()

        print("Final prediction size:", pred.shape)

        if destination is not None:
            save_flow_image(
                pred,
                f"{destination}_predicted.png",
                "RAFT Optical Flow Prediction"
            )
        plt.title("RAFT Optical Flow Prediction")
        plt.axis("off")

        plt.savefig(f"{destination}/predicted_from_{self.model_name}.png")     

        return pred

    def test_predictions(
        self, truth_path, img1_path, img2_path,
        destination=None, method="original"
    ):
        gt = load_ground_truth(truth_path)

        pred = self.calculate_from_images(
            img1_path,
            img2_path,
            destination,
            method
        )

        # Resize GT's spatial grid to RAFT resolution if necessary.
        # Do not scale u/v magnitudes here.
        if gt.shape[-2:] != pred.shape[-2:]:
            gt = F.interpolate(
                gt.unsqueeze(0),
                size=pred.shape[-2:],
                mode="bilinear",
                align_corners=False
            )[0]

        print("Ground truth size:", gt.shape)
        print("Prediction size:", pred.shape)

        if destination is not None:
            save_flow_image(
                gt,
                f"{destination}_truth.png",
                "Ground Truth Flow"
            )

        return calculate_error(gt, pred)


def load_ground_truth(truth_path):
    # Load Spring ground truth, automatically finding the flow dataset
    with h5py.File(truth_path, "r") as f:
        candidates = []

        def find_flow_dataset(name, obj):
            if isinstance(obj, h5py.Dataset):
                shape = obj.shape

                if len(shape) == 3 and (
                    shape[-1] == 2 or shape[0] == 2
                ):
                    candidates.append(name)

        f.visititems(find_flow_dataset)

        if len(candidates) == 0:
            raise ValueError(
                "No 2D flow dataset with 2 channels found."
            )

        if len(candidates) > 1:
            raise ValueError(
                f"Multiple possible flow datasets found: {candidates}"
            )

        dataset_name = candidates[0]

        print("Using dataset:", dataset_name)

        gt = np.asarray(f[dataset_name])

    # Convert GT to [2, H, W]
    if gt.ndim == 3 and gt.shape[-1] == 2:
        gt = np.moveaxis(gt, -1, 0)

    elif gt.ndim == 3 and gt.shape[0] == 2:
        pass

    else:
        raise ValueError(f"Unexpected GT shape: {gt.shape}")

    return torch.from_numpy(gt.astype(np.float32))


def save_flow_image(flow, destination, title):
    flow_vis = flow.detach().clone().float().cpu()

    # Replace NaN and Inf values for visualization only
    flow_vis = torch.nan_to_num(
        flow_vis,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    flow_rgb = flow_to_image(flow_vis)

    plt.figure(figsize=(10, 6))
    plt.imshow(flow_rgb.permute(1, 2, 0).numpy())
    plt.title(title)
    plt.axis("off")
    plt.savefig(destination)
    plt.close()


def calculate_error(gt, pred):
    # Valid pixels: remove NaN and Inf values
    valid = (
        torch.isfinite(gt).all(dim=0) &
        torch.isfinite(pred).all(dim=0)
    )

    if not valid.any():
        raise ValueError("No valid pixels available for evaluation.")

    # Endpoint error, in pixels
    epe = torch.linalg.vector_norm(pred - gt, dim=0)
    epe_valid = epe[valid]

    gt_mag = torch.linalg.vector_norm(gt, dim=0)[valid]
    pred_mag = torch.linalg.vector_norm(pred, dim=0)[valid]

    print("\nGT flow magnitude:")
    print("Mean:", gt_mag.mean().item())
    print("Median:", gt_mag.median().item())
    print("Max:", gt_mag.max().item())

    print("\nGT contains NaN:", torch.isnan(gt).any().item())
    print("GT contains Inf:", torch.isinf(gt).any().item())

    print("NaN count:", torch.isnan(gt).sum().item())
    print("Inf count:", torch.isinf(gt).sum().item())
    print("Total values:", gt.numel())

    print("\nRAFT flow magnitude:")
    print("Mean:", pred_mag.mean().item())
    print("Median:", pred_mag.median().item())
    print("Max:", pred_mag.max().item())

    results = {
        "valid_pixels": valid.sum().item(),
        "mean_epe": epe_valid.mean().item(),
        "median_epe": epe_valid.median().item(),
        "p90_epe": torch.quantile(epe_valid, 0.90).item(),
        "max_epe": epe_valid.max().item(),
        "gt_mean_magnitude": gt_mag.mean().item(),
        "pred_mean_magnitude": pred_mag.mean().item()
    }

    print(f"\nValid pixels: {results['valid_pixels']}")
    print(f"Mean EPE:     {results['mean_epe']:.4f} px")
    print(f"Median EPE:   {results['median_epe']:.4f} px")
    print(f"90th pct EPE: {results['p90_epe']:.4f} px")
    print(f"Max EPE:      {results['max_epe']:.4f} px")

    return results


# Compatibility wrappers for existing code
_default_model = None


def get_model(model = None):
    global _default_model

    if _default_model is None:
        _default_model = SmokeRAFT(model = model)

    return _default_model


def calculate_from_images(
    img1_path, img2_path, destination=None, method="original"
):
    return get_model().calculate_from_images(
        img1_path,
        img2_path,
        destination,
        method
    )


def test_predictions(
    truth_path, img1_path, img2_path,
    destination=None, method="original", model = None
):
    return get_model(model).test_predictions(
        truth_path,
        img1_path,
        img2_path,
        destination,
        method
    )