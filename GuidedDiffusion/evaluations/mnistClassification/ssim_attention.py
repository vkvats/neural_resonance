import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
import os
from PIL import Image
from tqdm import tqdm

#####################################################################################################
class SSIMAttention(nn.Module):
    def __init__(self, in_channels, out_channels, window_size=5, C1=1e-4, C2=9e-4, temperature=1.0, learnable_constants=False):
        """
        SSIM-based self-attention with temperature scaling and optional learnable C1, C2.
        
        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels (for Q, K, V).
            window_size: Size of the local window (should be odd).
            C1, C2: Stability constants for SSIM.
            temperature: Temperature scaling factor applied to the SSIM score.
            learnable_constants: If True, C1 and C2 are learnable parameters.
        """
        super(SSIMAttention, self).__init__()
        self.window_size = window_size
        self.temperature = temperature
        self.padding = window_size // 2  # to preserve spatial dimensions

        if learnable_constants:
            self.C1 = nn.Parameter(torch.tensor(C1, dtype=torch.float32))
            self.C2 = nn.Parameter(torch.tensor(C2, dtype=torch.float32))
        else:
            # Register as buffers so they are part of the module but not updated
            self.register_buffer("C1", torch.tensor(C1, dtype=torch.float32))
            self.register_buffer("C2", torch.tensor(C2, dtype=torch.float32))

        # Linear projections to obtain Q, K, V feature maps
        self.query_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.key_conv   = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        
    def forward(self, x):
        """
        Args:
            x: Input tensor of shape [B, in_channels, H, W]
        
        Returns:
            Output tensor of shape [B, out_channels, H, W]
        """
        B, _, H, W = x.size()
        num_positions = H * W

        # Compute feature maps for query, key, and value
        Q = self.query_conv(x)  # [B, out_channels, H, W]
        K = self.key_conv(x)
        V = self.value_conv(x)
        
        # Extract local patches (each patch is a flattened vector of the local window)
        Q_patches = F.unfold(Q, kernel_size=self.window_size, padding=self.padding)  # [B, d, N]
        K_patches = F.unfold(K, kernel_size=self.window_size, padding=self.padding)  # [B, d, N]
        # where d = out_channels * (window_size^2) and N = H*W
        
        # Compute per-patch statistics
        mu_Q = Q_patches.mean(dim=1)                       # [B, N]
        mu_K = K_patches.mean(dim=1)                       # [B, N]
        sigma_Q = Q_patches.var(dim=1, unbiased=False)      # [B, N]
        sigma_K = K_patches.var(dim=1, unbiased=False)      # [B, N]
        
        # Center the patches
        Q_centered = Q_patches - mu_Q.unsqueeze(1)         # [B, d, N]
        K_centered = K_patches - mu_K.unsqueeze(1)         # [B, d, N]
        
        # Compute covariance for each pair of patches via batched matrix multiplication:
        cov = torch.bmm(Q_centered.transpose(1, 2), K_centered) / Q_centered.size(1)  # [B, N, N]
        
        # Compute pairwise SSIM components using outer products
        mu_prod = torch.bmm(mu_Q.unsqueeze(2), mu_K.unsqueeze(1))  # [B, N, N]
        num1 = 2 * mu_prod + self.C1
        den1 = (mu_Q.unsqueeze(2)**2 + mu_K.unsqueeze(1)**2 + self.C1)
        num2 = 2 * cov + self.C2
        den2 = (sigma_Q.unsqueeze(2) + sigma_K.unsqueeze(1) + self.C2)
        
        ssim = (num1 * num2) / (den1 * den2 + 1e-8)  # [B, N, N]

        # Apply temperature scaling
        ssim = ssim / self.temperature
        
        # Compute attention weights using softmax over the key positions for each query
        attn = F.softmax(ssim, dim=-1)  # [B, N, N]
        
        # Prepare V for aggregation: reshape V to [B, out_channels, N]
        V_flat = V.view(B, -1, num_positions)
        
        # Aggregate the value features using the attention weights
        out_flat = torch.bmm(V_flat, attn.transpose(1,2))  # [B, out_channels, N]
        out = out_flat.view(B, -1, H, W)  # [B, out_channels, H, W]
        
        return out, attn
    
#####################################################################################################
class LocalSSIMAttention(nn.Module):
    def __init__(self, in_channels, out_channels, attn_window=5, C1=1e-4, C2=9e-4, temperature=1.0, learnable_constants=False):
        """
        Local SSIM-based self-attention with temperature scaling and optional learnable constants.
        This version restricts each query to attend only over a local neighborhood (attn_window x attn_window).
        
        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            attn_window: The local attention window size (should be odd).
            C1, C2: Stability constants.
            temperature: Temperature scaling factor.
            learnable_constants: If True, C1 and C2 become learnable.
        """
        super(LocalSSIMAttention, self).__init__()
        self.attn_window = attn_window
        self.temperature = temperature
        self.pad = attn_window // 2  # to preserve spatial dimensions

        if learnable_constants:
            self.C1 = nn.Parameter(torch.tensor(C1, dtype=torch.float32))
            self.C2 = nn.Parameter(torch.tensor(C2, dtype=torch.float32))
        else:
            self.register_buffer("C1", torch.tensor(C1, dtype=torch.float32))
            self.register_buffer("C2", torch.tensor(C2, dtype=torch.float32))

        # Projections for Q, K, V
        self.query_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.key_conv   = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
    
    def forward(self, x):
        """
        Args:
            x: Input tensor of shape [B, in_channels, H, W]
        Returns:
            Output tensor of shape [B, out_channels, H, W]
        """
        B, _, H, W = x.size()
        
        # Compute Q, K, V feature maps.
        Q = self.query_conv(x)  # [B, out_channels, H, W]
        K = self.key_conv(x)    # [B, out_channels, H, W]
        V = self.value_conv(x)  # [B, out_channels, H, W]
        
        # For local attention, extract neighborhoods from K and V.
        # Each column in K_unfold is a flattened patch of size attn_window^2.
        K_unfold = F.unfold(K, kernel_size=self.attn_window, padding=self.pad)  
        V_unfold = F.unfold(V, kernel_size=self.attn_window, padding=self.pad)
        # Both K_unfold and V_unfold have shape [B, out_channels * (attn_window^2), N] with N = H*W.
        
        # Reshape them to get local windows per query location.
        attn_area = self.attn_window * self.attn_window
        K_windows = K_unfold.view(B, -1, attn_area, H * W)  # [B, out_channels, attn_area, N]
        V_windows = V_unfold.view(B, -1, attn_area, H * W)  # [B, out_channels, attn_area, N]
        # Permute to shape [B, N, attn_area, out_channels]
        K_windows = K_windows.permute(0, 3, 2, 1)
        V_windows = V_windows.permute(0, 3, 2, 1)
        
        # Flatten Q to [B, N, out_channels] where N = H*W.
        Q_flat = Q.view(B, -1, H * W).transpose(1, 2)  # [B, N, out_channels]
        # Expand Q to compare with each element in the local window.
        Q_expanded = Q_flat.unsqueeze(2).expand(-1, -1, attn_area, -1)  # [B, N, attn_area, out_channels]
        
        # Compute SSIM between Q and each key vector in the local window.
        mu_Q = Q_expanded.mean(dim=-1, keepdim=True)       # [B, N, attn_area, 1]
        mu_K = K_windows.mean(dim=-1, keepdim=True)          # [B, N, attn_area, 1]
        sigma_Q = ((Q_expanded - mu_Q) ** 2).mean(dim=-1, keepdim=True)
        sigma_K = ((K_windows - mu_K) ** 2).mean(dim=-1, keepdim=True)
        sigma_QK = ((Q_expanded - mu_Q) * (K_windows - mu_K)).mean(dim=-1, keepdim=True)
        
        num1 = 2 * mu_Q * mu_K + self.C1
        den1 = mu_Q**2 + mu_K**2 + self.C1
        num2 = 2 * sigma_QK + self.C2
        den2 = sigma_Q + sigma_K + self.C2
        
        ssim = (num1 * num2) / (den1 * den2 + 1e-8)  # [B, N, attn_area, 1]
        ssim = ssim.squeeze(-1)  # [B, N, attn_area]
        
        # Apply temperature scaling.
        ssim = ssim / self.temperature
        
        # Compute softmax over the attn_area dimension to get normalized attention weights.
        attn_weights = F.softmax(ssim, dim=-1)  # [B, N, attn_area]
        
        # Aggregate the value vectors using these weights.
        attn_weights = attn_weights.unsqueeze(-1)  # [B, N, attn_area, 1]
        out_local = (V_windows * attn_weights).sum(dim=2)  # [B, N, out_channels]
        
        # Reshape back to spatial dimensions.
        out = out_local.transpose(1, 2).view(B, -1, H, W)
        return out, attn_weights
    
#####################################################################################################
    
def ssim(q, k, C1=1e-4, C2=9e-4, temperature=0.1):
    """Compute Structural Similarity Index (SSIM) between query and key tensors with temperature scaling."""
    mu_q = q.mean(dim=-1, keepdim=True)
    mu_k = k.mean(dim=-1, keepdim=True)
    sigma_q = ((q - mu_q) ** 2).mean(dim=-1, keepdim=True)
    sigma_k = ((k - mu_k) ** 2).mean(dim=-1, keepdim=True)
    sigma_qk = ((q - mu_q) * (k - mu_k)).mean(dim=-1, keepdim=True)
    
    ssim_score = ((2 * mu_q * mu_k + C1) * (2 * sigma_qk + C2)) / \
                 ((mu_q ** 2 + mu_k ** 2 + C1) * (sigma_q + sigma_k + C2))
    
    # Apply temperature scaling to sharpen attention weights
    ssim_score = ssim_score / temperature
    return ssim_score.squeeze(-1)  # Ensure proper shape

class SSIMAttentionv3(nn.Module):
    def __init__(self, in_channels, temperature=0.1):
        super(SSIMAttentionv3, self).__init__()
        self.in_channels = in_channels
        self.temperature = temperature
        
        # Learnable transformations
        self.query_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        B, C, H, W = x.shape
        
        # Compute query, key, and value
        query = self.query_conv(x).view(B, C // 8, H * W).permute(0, 2, 1)  # (B, H*W, C//8)
        key = self.key_conv(x).view(B, C // 8, H * W).permute(0, 2, 1)  # (B, H*W, C//8)
        value = self.value_conv(x).view(B, C, H * W)  # (B, C, H*W)
        
        # Compute SSIM-based attention scores with temperature scaling
        attention = ssim(query, key, temperature=self.temperature)  # (B, H*W)
        attention = self.softmax(attention).unsqueeze(1)  # Normalize and reshape to (B, 1, H*W)
        
        # Apply attention to values
        out = value * attention  # Element-wise multiplication
        out = out.view(B, C, H, W)  # Reshape back to 2D
        
        return out, attention.squeeze(1)
    

########################## Multi-Head SSIM Attention ########################
class MultiHeadSSIMAttention(nn.Module):
    def __init__(self, in_channels, out_channels, num_heads=4, window_size=5, C1=1e-4, C2=9e-4, temperature=1.0, learnable_constants=False):
        """
        Multi-Head SSIM-based self-attention with temperature scaling and optional learnable C1, C2.
        
        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            num_heads: Number of attention heads.
            window_size: Local window size for SSIM computation.
            C1, C2: Stability constants for SSIM.
            temperature: Temperature scaling factor applied to the SSIM score.
            learnable_constants: If True, C1 and C2 are learnable parameters.
        """
        super(MultiHeadSSIMAttention, self).__init__()
        assert out_channels % num_heads == 0, "out_channels must be divisible by num_heads"
        
        self.num_heads = num_heads
        self.window_size = window_size
        self.temperature = temperature
        self.padding = window_size // 2  # to maintain spatial dimensions
        self.head_dim = out_channels // num_heads  # Channel dimension per head

        if learnable_constants:
            self.C1 = nn.Parameter(torch.tensor(C1, dtype=torch.float32))
            self.C2 = nn.Parameter(torch.tensor(C2, dtype=torch.float32))
        else:
            self.register_buffer("C1", torch.tensor(C1, dtype=torch.float32))
            self.register_buffer("C2", torch.tensor(C2, dtype=torch.float32))

        # Per-head query, key, and value projections
        self.query_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

        # Final output projection
        self.out_proj = nn.Conv2d(out_channels, out_channels, kernel_size=1)

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape [B, in_channels, H, W]
        
        Returns:
            out: Output tensor of shape [B, out_channels, H, W]
            attn: Attention maps from all heads [B, num_heads, H*W, H*W]
        """
        B, _, H, W = x.shape
        N = H * W  # Number of spatial locations

        # Compute Q, K, V and reshape for multiple heads
        Q = self.query_conv(x).view(B, self.num_heads, self.head_dim, H, W)  # [B, num_heads, head_dim, H, W]
        K = self.key_conv(x).view(B, self.num_heads, self.head_dim, H, W)
        V = self.value_conv(x).view(B, self.num_heads, self.head_dim, H, W)

        # Extract local patches using unfolding operation
        Q_patches = F.unfold(Q.view(B * self.num_heads, self.head_dim, H, W), kernel_size=self.window_size, padding=self.padding)
        K_patches = F.unfold(K.view(B * self.num_heads, self.head_dim, H, W), kernel_size=self.window_size, padding=self.padding)
        
        # Reshape to [B, num_heads, head_dim, window_size^2, N]
        Q_patches = Q_patches.view(B, self.num_heads, self.head_dim, -1, N)
        K_patches = K_patches.view(B, self.num_heads, self.head_dim, -1, N)

        # Compute per-patch statistics
        mu_Q = Q_patches.mean(dim=2)  # [B, num_heads, window_size^2, N]
        mu_K = K_patches.mean(dim=2)  # [B, num_heads, window_size^2, N]
        sigma_Q = Q_patches.var(dim=2, unbiased=False)
        sigma_K = K_patches.var(dim=2, unbiased=False)
        
        # Center the patches
        Q_centered = Q_patches - mu_Q.unsqueeze(2)  # [B, num_heads, head_dim, window_size^2, N]
        K_centered = K_patches - mu_K.unsqueeze(2)
        
        # Compute covariance
        cov = (Q_centered * K_centered).mean(dim=2)  # [B, num_heads, window_size^2, N]

        # Compute pairwise SSIM scores
        num1 = 2 * mu_Q * mu_K + self.C1
        den1 = (mu_Q ** 2 + mu_K ** 2 + self.C1)
        num2 = 2 * cov + self.C2
        den2 = (sigma_Q + sigma_K + self.C2)
        
        ssim = (num1 * num2) / (den1 * den2 + 1e-8)  # [B, num_heads, window_size^2, N]

        # Apply temperature scaling
        ssim = ssim / self.temperature

        # Compute attention weights
        attn = F.softmax(ssim, dim=-2)  # [B, num_heads, window_size^2, N]

        # Reshape V and apply attention
        V_patches = F.unfold(V.view(B * self.num_heads, self.head_dim, H, W), kernel_size=self.window_size, padding=self.padding)
        V_patches = V_patches.view(B, self.num_heads, self.head_dim, -1, N)  # [B, num_heads, head_dim, window_size^2, N]

        # Apply attention to values
        out_patches = (V_patches * attn.unsqueeze(2)).sum(dim=-2)  # [B, num_heads, head_dim, N]
        
        # Reshape back to spatial dimensions
        out = out_patches.view(B, self.num_heads * self.head_dim, H, W)  # [B, out_channels, H, W]
        out = self.out_proj(out)  # Apply final projection

        return out, attn

    
######################## SSIM Classification Model ########################
# class SSIMClassificationModel(nn.Module):
#     def __init__(self, num_classes=10):
#         super(SSIMClassificationModel, self).__init__()
#         self.initial_conv = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)  # Initial conv layer
#         self.attn1 = SSIMAttentionv3(16) #LocalSSIMAttention(16,16)
#         self.conv1 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
#         self.attn2 = SSIMAttentionv3(32) #LocalSSIMAttention(32,32)
#         self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
#         self.attn3 = SSIMAttentionv3(64) #LocalSSIMAttention(64,64)
#         self.conv3 = nn.Conv2d(64,128, kernel_size=3, stride=1, padding=1)
#         self.attn4 = SSIMAttentionv3(128) #LocalSSIMAttention(128,128)
#         self.pool = nn.AdaptiveAvgPool2d(1)
#         self.fc = nn.Linear(128, num_classes)  # Classification layer

#     def forward(self, x, attentionmap=False):
#         x = self.initial_conv(x)
#         x, a1 = self.attn1(x)
#         x = self.conv1(x)
#         x, a2 = self.attn2(x)
#         x = self.conv2(x)
#         x, a3 = self.attn3(x)
#         x = self.conv3(x)
#         x, a4 = self.attn4(x)
#         x = self.pool(x).view(x.size(0), -1)  # Global pooling
#         x = self.fc(x)  # Classification
#         return x if not attentionmap else (x, a1, a2, a3, a4)
    

class SSIMClassificationModel(nn.Module):
    def __init__(self, num_classes=10, attentionType="local"):
        super(SSIMClassificationModel, self).__init__()
        # Initial convolutional block.
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)  # Input: MNIST grayscale (1 channel).
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)  # Reduce spatial size to 14x14.
        
        # Insert the LocalSSIMAttention module.
        if attentionType == "local":
            self.attn0 = LocalSSIMAttention(in_channels=32, out_channels=32, attn_window=5, temperature=1.0, learnable_constants=False)
            self.attn1 = LocalSSIMAttention(in_channels=64, out_channels=64, attn_window=5, temperature=1.0, learnable_constants=False)
            self.attn2 = LocalSSIMAttention(in_channels=128, out_channels=128, attn_window=5, temperature=1.0, learnable_constants=False)
        elif attentionType == "local_learnable": 
            self.attn0 = LocalSSIMAttention(in_channels=32, out_channels=32, attn_window=5, temperature=1.0, learnable_constants=True)
            self.attn1 = LocalSSIMAttention(in_channels=64, out_channels=64, attn_window=5, temperature=1.0, learnable_constants=True)
            self.attn2 = LocalSSIMAttention(in_channels=128, out_channels=128, attn_window=5, temperature=1.0, learnable_constants=True)
        elif attentionType == "efficient": 
            self.attn0 = SSIMAttentionv3(32) 
            self.attn1 = SSIMAttentionv3(64) 
            self.attn2 = SSIMAttentionv3(128)
        elif attentionType == "extended": 
            self.attn0 = SSIMAttention(in_channels=32, out_channels=32, window_size=5, C1=1e-4, C2=9e-4, temperature=1.0, learnable_constants=False) 
            self.attn1 = SSIMAttention(in_channels=64, out_channels=64, window_size=5, C1=1e-4, C2=9e-4, temperature=1.0, learnable_constants=False) 
            self.attn2 = SSIMAttention(in_channels=128, out_channels=128, window_size=5, C1=1e-4, C2=9e-4, temperature=1.0, learnable_constants=False)
        elif attentionType == "extended_learnable":
            self.attn0 = SSIMAttention(in_channels=32, out_channels=32, window_size=5, C1=1e-4, C2=9e-4, temperature=1.0, learnable_constants=True) 
            self.attn1 = SSIMAttention(in_channels=64, out_channels=64, window_size=5, C1=1e-4, C2=9e-4, temperature=1.0, learnable_constants=True)
            self.attn2 = SSIMAttention(in_channels=128, out_channels=128, window_size=5, C1=1e-4, C2=9e-4, temperature=1.0, learnable_constants=True)
        elif attentionType == "multihead_extended": 
            self.attn0 = MultiHeadSSIMAttention(in_channels=32, out_channels=32, num_heads=4, window_size=5, C1=1e-4, C2=9e-4, temperature=1.0, learnable_constants=False) 
            self.attn1 = MultiHeadSSIMAttention(in_channels=64, out_channels=64, num_heads=4, window_size=5, C1=1e-4, C2=9e-4, temperature=1.0, learnable_constants=False) 
            self.attn2 = MultiHeadSSIMAttention(in_channels=128, out_channels=128, num_heads=4, window_size=5, C1=1e-4, C2=9e-4, temperature=1.0, learnable_constants=False)

        
        # Additional convolutional block.
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2, 2)  # Reduce spatial size to 7x7.
        
        # Fully connected classification head.
        self.fc = nn.Linear(128 * 8*8, num_classes)
        
    def forward(self, x, attentionmap=False):
        # Block 1
        x, a0 = self.attn0(self.conv1(x))
        x = F.relu(self.bn1(x))   # [B, 32, 28, 28]
        x, a1 = self.attn1(self.conv2(x))
        x = F.relu(self.bn2(x))     # [B, 64, 28, 28]
        x = self.pool(x)                        # [B, 64, 14, 14]
        # Block 2
        x, a2 = self.attn2(self.conv3(x))
        x = F.relu(self.bn3(x))     # [B, 128, 14, 14]
        x = self.pool2(x)                       # [B, 128, 7, 7]
        x = torch.flatten(x, start_dim=1)             # Flatten: [B, 128*7*7]
        # print(x.shape)
        x = self.fc(x)                        # [B, num_classes]
        return x if not attentionmap else (x, a0, a1, a2)
    

#####################################################################################################
# Load MNIST dataset
def load_data(batch_size=128, dataset="mnist"):
    if dataset in  ["mnist", 'cifar10']: 
        transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor()
        ])
        if dataset == "mnist": 
            train_dataset = datasets.MNIST(root="./data", train=True, transform=transform, download=True)
            test_dataset = datasets.MNIST(root="./data", train=False, transform=transform, download=True)
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        elif dataset == "cifar10": 
            train_dataset = datasets.MNIST(root="./data", train=True, transform=transform, download=True)
            test_dataset = datasets.MNIST(root="./data", train=False, transform=transform, download=True)
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    if dataset == "flower102": 
        pass
    return train_loader, test_loader

# Training loop
def train_model(model, train_loader, test_loader, num_epochs=10, lr=0.001):
    device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in tqdm(range(num_epochs)):
        model.train()
        running_loss = 0.0
        correct, total = 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}, Accuracy: {100*correct/total:.2f}%")

    # Evaluate on test set
    if epoch % 5 == 0:
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        print(f"Test Accuracy: {100*correct/total:.2f}%")

    torch.save(model.state_dict(), f"./../checkpoints/{attentiontype}.ckpt")
    print("Model saved successfully!")

# Run training ussing "torchrun --nproc_per_node=1 ssim_attention.py"
if __name__ == "__main__":
    train_loader, test_loader = load_data(batch_size=128, dataset="mnist")
    attentiontype = "multihead_extended" ## local, local_learnable, efficient, extended, extended_learnable
    print(f"============== trianing with attention type: {attentiontype} ====================")
    model = SSIMClassificationModel(num_classes=10, attentionType=attentiontype) 
    train_model(model, train_loader, test_loader, num_epochs=10, lr=0.001)
