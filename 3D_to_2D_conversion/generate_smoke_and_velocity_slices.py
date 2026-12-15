from scalarflow_utils import (load_file, get_velocity_z_slice, get_density_z_slice)
import numpy as np
import matplotlib.pyplot as plt
import os

###########
## For anyone who wants to run this locally to generate slices:
##   - Change the sim_folder path in the extraction function call 
#         to match a locally downloaded sim folder 
#    - Change DATA_ROOT when running small subset extraction
#    - Jess 12/7/26
###########

# in 3D_to_2D_conversion folder:
DATA_ROOT = "3D_to_2D_conversion/sliced_data/sim_000000"


## generates a smoke image from a density_file in sim_000000 at a given Z-index
## density          : loaded density array
## density_file     : string - ex, "density_000102.npz" 
## z_index          : number - ex, 50
## output_path      : output path for smoke image
def generate_smoke_image(density, density_file, z_index, output_path):
    #print(density_file, "Shape: ", density.shape)
    # Extract the 2D density slice
    z_slice = get_density_z_slice(density, z_index)
    #print (density_file, "slice at Z=", z_index, "Shape: ", z_slice.shape)

    ## make image name 
    ## ex - density_000102_Z50.png for Z = 50
    image_name = density_file.replace(".npz", f"_Z{z_index}.png")
    image_path = os.path.join(output_path, image_name)
    
    ## save image to folder
    plt.imsave(
        image_path,
        z_slice.T,
        cmap="gray"
    )


## generates the 2D x * y velocity field from a velocity_file in sim_000000 at a given Z-index
## velocity         : loaded velocity array
## velocity_file    : string - ex, "velocity_000102.npz" 
## z_index          : number - ex, 50
##
## which can then have its x and y components accessed via:
##      data = np.load("velocity_000102_Z50.npz")
##      vx = data["vx"]
##      vy = data["vy"]
def generate_2D_velocity_slice(velocity, velocity_file, z_index, output_path):
    # Extract the 2D velocity slice
    z_slice = get_velocity_z_slice(velocity, z_index)

    # all x and y velocities
    vx = z_slice[:, :, 0]
    vy = z_slice[:, :, 1]

    ## make image name
    ## ex - velocity_000102_Z50 for Z= 50
    output_name = velocity_file.replace(".npz", f"_Z{z_index}.npz")
    output_file = os.path.join(output_path, output_name)

    # save 2D velocity field to folder
    np.savez(output_file, vx=vx.T, vy=vy.T)



# This is for velocity field visualization, not needed for 2D velocity/density slices.
# global_max_vel = 0
# for x in range(first_image_index, last_image_index):
#     velocity_file_name = f"velocity_000{x}.npz"
#     velocity = load_file(velocity_file_name, sim_folder)
#     z_slice = get_velocity_z_slice(velocity, Z_Index)
#     vx = z_slice[:, :, 0]
#     vy = z_slice[:, :, 1]
#     magnitude = np.sqrt(vx**2 + vy**2)
#     global_max_vel = max(global_max_vel, np.max(magnitude))
# for x in range(first_image_index, last_image_index):
#     # this was just for the velocity field animation for 11/11's meeting
#     #generate_velocity_image(velocity_file_name, Z_Index, global_max_vel)
# ~~
## generates visualized velocity field for a velocity file at a specified z-value
## velocity_file    : string - ex, "velocity_000102.npz" 
## z_index          : number - ex, 50
## max_vel          : number - to standardize plotting
## sim_folder       : local path to sim folder
def generate_velocity_image(velocity_file, z_index, max_vel, sim_folder):
    # Load the velocity field
    velocity = load_file(velocity_file, sim_folder)
    
    # Extract the 2D velocity slice
    z_slice = get_velocity_z_slice(velocity, z_index)
    
    vx = z_slice[:, :, 0] #all x-velocities
    vy = z_slice[:, :, 1] #all y-velocities
    #vz = z_slice[:, :, 2] #all z-velocities
    # print("velocity shape", velocity.shape)
    # print("2D slice shape:", z_slice.shape)
    # print("Vx shape:", vx.shape)
    # print("Vy shape:", vy.shape)
    # print("Vz shape:", vz.shape)
    
    # Calculate the 2D velocity magnitude
    magnitude = np.sqrt(vx**2 + vy**2)
   
    # Create the plot
    fig, ax = plt.subplots(figsize=(9, 6))
    
    # Plot velocity magnitude as the background
    image = ax.imshow(
        magnitude.T,
        origin="upper",
        cmap="inferno",
        vmin=0,
        vmax=max_vel
    )
    
    # makes grid for velocity arrows
    X, Y = np.meshgrid(
        np.arange(vx.shape[0]),
        np.arange(vx.shape[1]),
    )
    
    # plot arrows every 5 grid points
    ax.quiver(
        X[::5, ::5],
        Y[::5, ::5],
        vx.T[::5, ::5],
        vy.T[::5, ::5],
        color="lime",
        angles="xy",
        scale_units="xy",
        scale=1,
        width=0.003,
        headwidth=4
    )
    
    # Add labels and colorbar
    fig.colorbar(image, ax=ax, label="2D Velocity Magnitude")
    ax.set_title(f"{velocity_file} at Z = {z_index}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    
    # make image name and directory
    os.makedirs("velocity_images", exist_ok=True)
    image_name = velocity_file.replace(".npz", f"_Z{z_index}.png")
    image_path = os.path.join("velocity_images", image_name)
    
    # save and close figure
    fig.savefig(image_path, dpi=150, bbox_inches="tight")
    plt.close(fig)




# extracts smoke/velocity slices in a given range, from a given sim folder path, at a given z-index 
def extract_small_subset(sim_folder, z_index=50, 
                         first_frame=102, #inclusive
                         last_frame=117): #exclusive
    # make output paths
    density_output_path = os.path.join(sim_folder, "density_images")
    velocity_output_path = os.path.join(sim_folder, "velocity_slices")
    os.makedirs(density_output_path, exist_ok=True)
    os.makedirs(velocity_output_path, exist_ok=True)

    # loop to extract smoke/velocity slices
    for x in range(first_frame, last_frame):
        density_file_name = f"density_{x:06d}.npz"
        density = load_file(density_file_name, sim_folder)
        generate_smoke_image(density, density_file_name, z_index, density_output_path)
        
        velocity_file_name = f"velocity_{x:06d}.npz"
        velocity = load_file(velocity_file_name, sim_folder)
        generate_2D_velocity_slice(velocity, velocity_file_name, z_index, velocity_output_path)


# extracts all z-slices (as in, generates smoke images & 2D velocity fields) for all density & velocity files in a given path to a downloaded, extracted sim_folder
# sim_folder        : local path to sim folder
def extract_sim_folder_slices(sim_folder, sliced_location):
    density_output_path = os.path.join(sliced_location, "density_images")
    velocity_output_path = os.path.join(sliced_location, "velocity_slices")
    os.makedirs(density_output_path, exist_ok=True)
    os.makedirs(velocity_output_path, exist_ok=True)
    
    # loop through files in sim_folder
    for root, dirs, files in os.walk(sim_folder):
        dirs[:] = [d for d in dirs if d not in ("density_images", "velocity_slices")]
        for file in files:
            if file.startswith("density_") and file.endswith(".npz"): # generate smoke images
                data = load_file(file, sim_folder)
                for z in range(data.shape[2]):
                    generate_smoke_image(data, file, z, density_output_path)
            elif file.startswith("velocity_") and file.endswith(".npz"): # extract velocity slices
                data = load_file(file, sim_folder)
                for z in range(data.shape[2]):
                    generate_2D_velocity_slice(data, file, z, velocity_output_path)


# extracts smoke/velocity slices for all z values for all files for a range of locally downloaded sim folders.
def extract_multiple_sim_folders(first_sim=11, last_sim=28): 
    for i in range(first_sim, last_sim): #inclusive, exclusive for range
        print(f"Slicing sim folder {i}")

        folder = f"../data/sim_{i:06d}"
        extract_sim_folder_slices(sim_folder=folder, sliced_location=f"sliced_data/sim_{i:06d}")
         
       


# ~ Extract a small subset from one simulation
# extract_small_subset(DATA_ROOT, z_index=50, first_frame=102, last_frame=117)

# ~ Final check that dimensions match. And they did: Density image shape: (178, 100, 4) #Vx shape: (178, 100) #Vy shape: (178, 100)
# from PIL import Image
# import numpy as np
# import os
# image_path = os.path.join(DATA_ROOT, "density_images", "density_000102_Z50.png")
# velocity_path = os.path.join(DATA_ROOT, "velocity_slices", "velocity_000102_Z50.npz")
# density = np.array(Image.open(image_path))
# velocity = np.load(velocity_path)
# print("Density image shape:", density.shape)
# print("Vx shape:", velocity["vx"].shape)
# print("Vy shape:", velocity["vy"].shape)

# ~ Extract all frames and Z-slices from multiple simulations
# extract_multiple_sim_folders(first_sim=0, last_sim=6)

# extract_multiple_sim_folders()


# Generated figures for B-term report:
# ------------------------------------
# extract_small_subset(DATA_ROOT, z_index=50,
#                      first_frame=102, last_frame=104)

# velocity = load_file("velocity_000103.npz", DATA_ROOT)
# z_slice = get_velocity_z_slice(velocity, 50)
# max_vel = np.max(np.sqrt(z_slice[:, :, 0]**2 +
#                          z_slice[:, :, 1]**2))

# generate_velocity_image("velocity_000103.npz", 50,
#                         max_vel, DATA_ROOT)





