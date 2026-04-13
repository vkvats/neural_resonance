import torch
import numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

def apply_gaussian_blur(batch, kernel):
    """
    Apply Gaussian blur to a batch of images.
    
    Parameters
    ----------
    batch : torch.Tensor, shape (B, 1, H, W)
        Batch of grayscale images.
    kernel : torch.Tensor, shape (1, 1, k, k)
        Gaussian blur kernel.
        
    Returns
    -------
    blurred : torch.Tensor, shape (B, 1, H, W)
    """
    padding = kernel.size(-1) // 2
    return F.conv2d(batch, kernel, padding=padding)

def recursive_blur_iterations(initial_data, steps, kernel_size, sigma, batch_size,labels, device=None):
    """
    Iteratively blur an image dataset.
    
    Parameters
    ----------
    initial_data : torch.Tensor, shape (N, 1, H, W)
        The initial images to blur.
    steps : int
        Number of recursive blur iterations.
    kernel_size : int
        Must be odd.
    sigma : float
        Gaussian stddev.
    batch_size : int
    device : torch.device or None
    
    Returns
    -------
    all_iterations : list of torch.Tensor
        List of length `steps+1`, where element 0 is the initial data,
        and each subsequent element is the blurred dataset after that iteration.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build Gaussian kernel on device
    coords = torch.arange(kernel_size, device=device) - (kernel_size - 1) / 2
    gauss_1d = torch.exp(-(coords**2) / (2 * sigma**2))
    gauss_1d /= gauss_1d.sum()
    gauss_2d = gauss_1d[:, None] * gauss_1d[None, :]
    kernel = gauss_2d.unsqueeze(0).unsqueeze(0).to(device)  # shape (1,1,k,k)

    # Initialize
    current_data = initial_data.clone()

    for step in range(1, steps+1):
        print(f"Blurring generation:{step}")
        # Create DataLoader for current_data
        dataset = TensorDataset(current_data)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        blurred_batches = []
        for (imgs,) in loader:
            imgs = imgs.to(device)
            blurred = apply_gaussian_blur(imgs, kernel)
            blurred_batches.append(blurred.cpu())
        # Concatenate all batches
        current_data = torch.cat(blurred_batches, dim=0)

        ## Save np form of data
        current_data_np = current_data.detach().cpu().permute(0, 2, 3, 1).numpy()
        shape_str = "x".join([str(x) for x in current_data_np.shape])
        out_path = f"/nfs/thundurus/data/md0/NR/blurring/mnist{step}_samples_{shape_str}.npz"
        np.savez(out_path, current_data_np,labels)
    
    return None

# Example usage
if __name__ == "__main__":
    device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")
    # Load MNIST test images
    test = datasets.MNIST(root='./data', train=False, download=True, transform=transforms.ToTensor())
    images = torch.stack([img for img, _ in test], dim=0)  # shape (10000,1,28,28)
    labels = np.array([cls_ for _, cls_ in test])
    
    recursive_blur_iterations(
        initial_data=images, 
        steps=250, 
        kernel_size=5, 
        sigma=1.5, 
        batch_size=256, 
        device=device,
        labels=labels
    )
    print("Completed recursive blurring.")
