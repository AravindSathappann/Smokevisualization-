from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import argparse


def main():
    parser = argparse.ArgumentParser(description="Create a looping GIF from ScalarFlow smoke density frames")
    parser.add_argument("--input", default="../3D_to_2D_conversion/density_images", help="Folder containing density PNGs")
    parser.add_argument("--output", default="smoke_Z50.gif", help="Output GIF path")
    parser.add_argument("--start", type=int, default=102)
    parser.add_argument("--end", type=int, default=116, help="Last frame, inclusive")
    parser.add_argument("--z", type=int, default=50)
    parser.add_argument("--fps", type=float, default=10, help="Playback frames per second")
    parser.add_argument("--scale", type=int, default=4, help="Nearest-neighbor display enlargement")
    args = parser.parse_args()

    if args.fps <= 0 or args.scale < 1 or args.end < args.start:
        parser.error("fps and scale must be positive; end must be >= start")

    input_dir = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    for index in range(args.start, args.end + 1):
        file = input_dir / f"density_{index:06d}_Z{args.z}.png"
        if not file.is_file():
            raise FileNotFoundError(f"Missing input frame: {file}")
        with Image.open(file) as im:
            frame = im.convert("RGB")
            if args.scale > 1:
                frame = frame.resize((frame.width * args.scale, frame.height * args.scale), Image.Resampling.NEAREST)
            frames.append(frame)

    durations_ms = max(20, round(1000 / args.fps))
    frames[0].save(output_path, save_all=True, append_images=frames[1:], duration=durations_ms, loop=0, optimize=False)
    print(f"Saved {len(frames)} frames to: {output_path}")
    print(f"Playback speed: {args.fps:g} FPS ({durations_ms} ms per frame)")


if __name__ == "__main__":
    main()