from pathlib import Path
from PIL import Image

METHODS = ["original", "clahe", "gaussian", "clahe_gaussian", "normalize"]

input_dir = Path("raft_results")
output_dir = input_dir / "gifs"
output_dir.mkdir(parents=True, exist_ok=True)

# playback speed
duration_ms = 150   # 150 ms per frame = about 6.7 FPS
loop_forever = 0    # 0 means infinite loop
scale = 3           # enlarge frames for presentation

for method in METHODS:
    frame_paths = sorted(input_dir.glob(f"*_{method}_predicted.png"))

    if not frame_paths:
        print(f"No frames found for method: {method}")
        continue

    frames = []
    for path in frame_paths:
        img = Image.open(path).convert("RGB")

        if scale != 1:
            img = img.resize(
                (img.width * scale, img.height * scale),
                Image.Resampling.NEAREST
            )

        frames.append(img)

    output_path = output_dir / f"{method}_predicted.gif"

    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=loop_forever
    )

    print(f"Saved: {output_path}")

print("Done.")