import os
import numpy as np

def stack_npy_files(input_dir, output_dir, output_filename="stacked_images.npz"):
    """
    Loads all .npy files from `input_dir`, stacks them into one NumPy array,
    and saves the result as a .npz archive in `output_dir`.

    Args:
        input_dir (str): Path to the directory containing .npy files.
        output_dir (str): Path to the directory where the .npz file will be saved.
        output_filename (str): Name of the output .npz file (default "stacked_images.npz").
    """
    # Create the output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Find all .npy files in the input directory
    npy_files = [f for f in os.listdir(input_dir) if f.endswith(".npy")]
    npy_files.sort()  # sort for consistent ordering
    print(len(npy_files))

    # Load each .npy file into a list
    arrays = []
    for fname in npy_files:
        path = os.path.join(input_dir, fname)
        arr = np.load(path)
        arrays.append(arr)

    if not arrays:
        raise ValueError(f"No .npy files found in {input_dir}")

    # Stack into a single array along a new first axis
    stacked = np.stack(arrays, axis=0)  # shape: (N, H, W, ...)

    # Save as a .npz archive
    output_path = os.path.join(output_dir, output_filename)
    np.savez(output_path, images=stacked)
    print(f"Saved stacked array of shape {stacked.shape} to {output_path}")

input_directory = "/nfs/thundurus/data/md0/InfDiffImgNetConditonal/trainDatasets/imgnet0_train"
output_directory = "/nfs/thundurus/data/md0/InfDiffImgNetConditonal/samples/imgnet0"
stack_npy_files(input_directory, output_directory, "samples_50000x128x128x3.npz")