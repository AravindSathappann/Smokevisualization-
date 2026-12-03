import numpy as np
from PIL import Image
from pathlib import Path

# Directory containing the current Python file
BASE_DIR = Path(__file__).resolve().parent
#sample a random batch from or sim folders
TESTING_FOLDERS = [0]
TRAINING_FOLDERS = [1, 2, 3, 4, 5]

def preproccess_image(image_path):
    img = Image.open(image_path)
    img = np.array(img)
    img = img[:, :, :3].transpose(2, 0, 1)
    # Normalize using a consistent dataset-wide scale
    bit_depth = img.dtype.itemsize * 8
    max_value = (2 ** bit_depth) - 1
    img = img.astype(np.float32) / max_value
    return img

def load_npz(flow_path):
    data = np.load(flow_path)
    ux = data["vx"] 
    uy = data["vy"] 
    return np.stack((ux, uy), axis=0)

def load_samples_for_training(z_min = 45, z_max = 60, t_min = 30, t_max = 100, sim_folders = TRAINING_FOLDERS):       
    if(t_max <= t_min):
        print("input error!, t_max must be greater than t_min")
        return

    N = (z_max - z_min) * (t_max - t_min) * len(sim_folders)
    first = np.array(Image.open(f"{BASE_DIR}/sliced_data/sim_000000/density_images/density_000000_Z0.png"))
    print(first.shape)
    H, W, C = first.shape
    
    t0_images = np.lib.format.open_memmap(
    f"{BASE_DIR}/training_dataset/density_t0_images.npy",
    mode="w+",
    dtype=np.float32,
    shape=(N, C-1, H, W)
    )

    t1_images = np.lib.format.open_memmap(
        f"{BASE_DIR}/training_dataset/density_t1_images.npy",
        mode="w+",
        dtype=np.float32,
        shape=(N,C-1, H, W)
    )
    
    flows = np.lib.format.open_memmap(
            f"{BASE_DIR}/training_dataset/velocities.npy",
            mode="w+",
            dtype=np.float32,
            shape=(N, 2, H, W)
        )
    n = 0
    for f in sim_folders:
        for i in range (t_min, t_max):
            for j in range(z_min, z_max):
                folder = f"sim_{f:06}"
                time_0 = f"_{i:06}"
                time_1 = f"_{(i+1):06}"
                depth = f"_Z{j}"
                image1_path = f"{BASE_DIR}/sliced_data/{folder}/density_images/density{time_0}{depth}.png"
                image2_path = f"{BASE_DIR}/sliced_data/{folder}/density_images/density{time_1}{depth}.png"
                flow_path = f"{BASE_DIR}/sliced_data/{folder}/velocity_slices/velocity{time_1}{depth}.npz"
                
                
                t0_images[n] = preproccess_image(image1_path)
                t1_images[n] = preproccess_image(image2_path)
                flows[n] = load_npz(flow_path)
                if n % 10 == 0:
                    print(n)
                n +=1
    t0_images.flush()
    t1_images.flush()
    flows.flush()       
                
                
#load_samples_for_training()




