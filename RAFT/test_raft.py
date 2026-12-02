import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
from torchvision.utils import flow_to_image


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


def pad_images(img1, img2):
    _, _, h, w = img1.shape
    min_h = max(128, h)
    min_w = max(128, w)
    pad_h = (8 - min_h % 8) % 8 + (min_h - h)
    pad_w = (8 - min_w % 8) % 8 + (min_w - w)
    return (F.pad(img1, (0, pad_w, 0, pad_h), mode="replicate"),
            F.pad(img2, (0, pad_w, 0, pad_h), mode="replicate"), h, w)


class SmokeRAFT:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        weights = Raft_Large_Weights.DEFAULT
        self.model = raft_large(weights=weights).to(self.device).eval()
        self.transforms = weights.transforms()
        print("RAFT device:", self.device)

    @torch.inference_mode()
    def calculate_from_images(self, img1_path, img2_path, destination=None, method="original"):
        img1 = cv2.imread(str(img1_path), cv2.IMREAD_COLOR)
        img2 = cv2.imread(str(img2_path), cv2.IMREAD_COLOR)
        if img1 is None or img2 is None:
            raise FileNotFoundError(f"Could not read images: {img1_path}, {img2_path}")
        if img1.shape != img2.shape:
            raise ValueError(f"Images have different sizes: {img1.shape} vs {img2.shape}")

        img1 = preprocess_smoke_image(img1, method)
        img2 = preprocess_smoke_image(img2, method)
        img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
        img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)
        img1 = torch.from_numpy(img1.copy()).permute(2, 0, 1).unsqueeze(0)
        img2 = torch.from_numpy(img2.copy()).permute(2, 0, 1).unsqueeze(0)
        img1, img2, h, w = pad_images(img1, img2)
        img1, img2 = self.transforms(img1, img2)
        flow = self.model(img1.to(self.device), img2.to(self.device))[-1]
        pred = flow[0, :, :h, :w].detach().cpu()  # [2, H, W], pixels/frame

        if destination is not None:
            flow_rgb = flow_to_image(torch.nan_to_num(pred)).permute(1, 2, 0).numpy()
            plt.imsave(str(destination) + "_predicted.png", flow_rgb)
        return pred


# Optional compatibility wrapper for existing code (model is loaded per call).
def calculate_from_images(img1_path, img2_path, destination=None, method="original"):
    return SmokeRAFT().calculate_from_images(img1_path, img2_path, destination, method)