import sys
sys.path.append("../3D_to_2D_conversion")
import torch
import cv2
import numpy as np
import torch.nn.functional as F
import os
import batch_sample
from torchvision.utils import flow_to_image
import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import tqdm as tqdm
from pathlib import Path

# Directory containing the current Python file
BASE_DIR = Path(__file__).resolve().parent

T0_IMAGES_PATH = f"{BASE_DIR}/../3D_to_2D_conversion/training_dataset/density_t0_images.npy"
T1_IMAGES_PATH = f"{BASE_DIR}/../3D_to_2D_conversion/training_dataset/density_t1_images.npy"
FLOWS_PATH = f"{BASE_DIR}/../3D_to_2D_conversion/training_dataset/velocities.npy"

def downscale(flow, scale):
    return F.avg_pool2d(flow, kernel_size=scale, stride=scale)/scale
def upscale(img, scale):
    return F.interpolate(img.unsqueeze(0), scale_factor=scale, mode='bilinear', align_corners=False)

def pad_to_multiple_of_8_flow(img):
    b, c, h, w = img.shape
    pad_y = (8 - h % 8)% 8
    pad_x = (8 - w % 8)% 8
    padded = F.pad(img, (0, pad_x, 0, pad_y), mode = "constant")
    return padded, h, w


def pad_to_multiple_of_8_img(img):
    b, c, h, w = img.shape
    pad_y = (8 - h % 8)% 8
    pad_x = (8 - w % 8)% 8
    padded = F.pad(img, (0, pad_x, 0, pad_y), mode = "replicate")
    return padded, h, w


class ScalarFlowDataset(Dataset):
    
    def __init__(self, t0_path, t1_path, flow_path, weights):
        self.scale = 4
        self.weights = weights
        if not os.path.exists(t0_path) or not os.path.exists(t1_path) or not os.path.exists(flow_path):
            batch_sample.load_samples_for_training()
        self.t0 = np.load(t0_path, mmap_mode="r")
        self.t1 = np.load(t1_path, mmap_mode="r")
        self.flow = np.load(flow_path, mmap_mode="r")

    def __len__(self):
        return len(self.t0)

    def __getitem__(self, idx):
        img1 = torch.from_numpy(self.t0[idx].copy()).float()
        img2 = torch.from_numpy(self.t1[idx].copy()).float()
        flow = torch.from_numpy(self.flow[idx].copy()).float()
        #upscale
        img1 = upscale(img1, self.scale)
        img1, h, w = pad_to_multiple_of_8_img(img1)
        img1 = img1.squeeze(0)
        img2 = upscale(img2, self.scale)
        img2, _, _ = pad_to_multiple_of_8_img(img2)
        img2 = img2.squeeze(0)
        flow = upscale(flow, self.scale)
        flow = flow.squeeze(0)
        flow[0] *=self.scale
        flow[1] *= self.scale
        flow, _, _ = pad_to_multiple_of_8_flow(flow.unsqueeze(0))
        flow = flow.squeeze(0)
        
        # [0, 1] -> [-1, 1]
        transforms = self.weights.transforms()
        img1, img2  = transforms(img1, img2)

        return img1, img2, flow, h, w
    
def loss(flow_preds, flow_gt, valid_mask = None):
    """
    flow_preds: list of [B, 2, H, W] predictions
    flow_gt:    [B, 2, H, W]
    valid_mask: [B, H, W], True for valid pixels
    """
    gamma = 0.8
    n = len(flow_preds)
    loss = 0.0

    if valid_mask is None:
        valid_mask = torch.ones_like(flow_gt[:, 0], dtype=torch.bool)

    for i, pred in enumerate(flow_preds):
        weight = gamma ** (n - i - 1)

        pixel_loss = (pred - flow_gt).abs()
        pixel_loss = pixel_loss * valid_mask.unsqueeze(1)

        loss += weight * pixel_loss.sum() / (
            valid_mask.sum() * 2 + 1e-8)

    return loss

import torch
from torchvision.models.optical_flow import (
    raft_large,
    Raft_Large_Weights
)

device = "cuda" if torch.cuda.is_available() else "cpu"

weights = Raft_Large_Weights.DEFAULT


dataset = ScalarFlowDataset(
    T0_IMAGES_PATH,
    T1_IMAGES_PATH,
    FLOWS_PATH, 
    weights
)

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    num_workers=4,
    pin_memory=True,
    persistent_workers=True
)


model = raft_large(weights=weights).to(device)
model.train()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-5,
    weight_decay=1e-5
)

epochs = 10

for epoch in range(epochs):
    print(f"starting epoch: {epoch}")
    running_loss = 0.0

    progress = tqdm.tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}")

    for img1, img2, flow_gt, h, w in progress:

        img1 = img1.to(device, non_blocking=True)
        img2 = img2.to(device, non_blocking=True)
        h = h.to(device)
        w = w.to(device)
        flow_gt = flow_gt.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        # RAFT returns a list of iterative predictions
        flow_predictions = model(
            img1,
            img2,
            num_flow_updates=12
        )
        B, C, H, W = img1.shape
        
        # H and W are the padded dimensions
        y = torch.arange(H, device=device)[None, :, None]  # [1, H, 1]
        x = torch.arange(W, device=device)[None, None, :]  # [1, 1, W]

        mask = (y < h[:, None, None]) & (x < w[:, None, None])
        mask = mask.unsqueeze(1)

        # Sequence loss
        loss_value = loss(
            flow_predictions,
            flow_gt, mask
        )

        loss_value.backward()

        # Prevent excessively large gradients
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        running_loss += loss_value.item()

        progress.set_postfix(
            loss=f"{loss_value.item():.5f}"
        )

    epoch_loss = running_loss / len(loader)

    print(
        f"Epoch {epoch+1}: "
        f"Average Loss = {epoch_loss:.6f}"
    )
    if epoch % 5 == 0 or epoch == epochs-1:
        # Save checkpoint
        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": epoch_loss
        }, f"models/long_raft_epoch_{epoch+1}.pth")




# idx = 500
# ##check we goot on gt vs. pred
# img1, img2, flow_gt, h, w = dataset.__getitem__(idx)

# fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# axes[0].imshow(dataset.t0[500].transpose(1, 2, 0), cmap="gray")
# axes[0].set_title("Original t0")

# axes[1].imshow(dataset.t1[500].transpose(1, 2, 0), cmap="gray")
# axes[1].set_title("Original t1")

# plt.savefig("test_images.png")
# with torch.no_grad():

#     flow_predictions = model(
#         img1.unsqueeze(0).to(device),
#         img2.unsqueeze(0).to(device),
#         num_flow_updates = 32
#     )
    
#     flow = flow_predictions[-1]
#     print(flow.shape)
#     flow = flow[:, :, :h, :w] # remove padding
#     print(flow.shape)
#     flow = downscale(flow, dataset.scale)
#     print(flow.shape)
#         # * 60 /200 (60 fps/ 200 pixels in frame)
#     pred = flow[0].detach().cpu()
    
#     flow_rgb = flow_to_image(flow)[0]

#     plt.figure(figsize=(10, 6))

#     plt.imshow(flow_rgb.permute(1, 2, 0).cpu().numpy())

#     plt.title("RAFT Optical Flow Prediction")
#     plt.axis("off")

#     plt.savefig("test_predicted.png")
    
#     flow_gt = flow_gt.unsqueeze(0)
#     flow_gt = flow_gt[:, :, :h, :w] # remove padding
#     flow_gt = downscale(flow_gt, dataset.scale).squeeze(0)
#     flow_gt[0] /= dataset.scale
#     flow_gt[1] /= dataset.scale

#     gt_rgb = flow_to_image(flow_gt.unsqueeze(0))[0]

#     plt.figure(figsize=(8, 6))
#     plt.imshow(gt_rgb.permute(1, 2, 0).cpu().numpy())
#     plt.title("Ground Truth Optical Flow")
#     plt.axis("off")
#     plt.savefig("gt_flow_rgb.png")
#     plt.close()
        
    



