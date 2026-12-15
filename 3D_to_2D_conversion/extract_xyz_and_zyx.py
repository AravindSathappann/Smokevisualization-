from scalarflow_utils import load_file
import numpy as np
import matplotlib.pyplot as plt
import os


# Extract a 2D slice using either spatial convention
def extract_slice(data, slice_index, component, convention):

    if convention == "XYZ":
        return data[:, :, slice_index, component].T

    elif convention == "ZYX":
        return data[slice_index, :, :, component]

    else:
        raise ValueError("Invalid spatial convention")


def save_density_slice(density, file, z_index,
                       output_path, convention):

    density_slice = extract_slice(
        density, z_index, 0, convention
    )

    image_name = file.replace(".npz", f"_Z{z_index}.png")

    plt.imsave(
        os.path.join(output_path, image_name),
        density_slice,
        cmap="gray",
        origin="upper"
    )


def save_velocity_slice(velocity, file, z_index,
                        output_path, convention):

    vx = extract_slice(velocity, z_index, 0, convention)
    vy = extract_slice(velocity, z_index, 1, convention)

    output_name = file.replace(".npz", f"_Z{z_index}.npz")

    np.savez(
        os.path.join(output_path, output_name),
        vx=vx,
        vy=vy
    )

def extract_both_conventions(sim_folder, output_root,
                             z_index=50,
                             first_frame=102,
                             last_frame=202):

    conventions = ["XYZ", "ZYX"]

    for convention in conventions:
        for folder in ["density_images", "velocity_slices"]:
            os.makedirs(
                os.path.join(output_root, convention, folder),
                exist_ok=True
            )

    for frame in range(first_frame, last_frame):

        density_file = f"density_{frame:06d}.npz"
        velocity_file = f"velocity_{frame:06d}.npz"

        density = load_file(density_file, sim_folder)
        velocity = load_file(velocity_file, sim_folder)

        for convention in conventions:

            density_path = os.path.join(
                output_root, convention, "density_images"
            )

            velocity_path = os.path.join(
                output_root, convention, "velocity_slices"
            )

            save_density_slice(
                density, density_file, z_index,
                density_path, convention
            )

            save_velocity_slice(
                velocity, velocity_file, z_index,
                velocity_path, convention
            )

        print(f"Completed frame {frame} for both conventions")


if __name__ == "__main__":

    DATA_ROOT = "3D_to_2D_conversion/sliced_data/sim_000000"

    OUTPUT_ROOT = os.path.join(
        DATA_ROOT, "alignment_experiment"
    )

    extract_both_conventions(
        DATA_ROOT,
        OUTPUT_ROOT,
        z_index=50,
        first_frame=102,
        last_frame=202
    )