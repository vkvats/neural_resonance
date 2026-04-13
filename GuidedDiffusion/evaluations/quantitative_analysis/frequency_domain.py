import numpy as np

class FrequencyDomainAnalysis:
    """
    A collection of functions to compute frequency-domain metrics
    for generational collapse analysis with batch support.
    
    All methods can accept a single image (2D array: HxW)
    or a batch of images (3D array: N x H x W) and will return metrics
    averaged over the batch.
    """

    def compute_average_power_spectrum(self, images, eps=1e-10):
        """
        Computes the average 2D power spectrum from a set of images.
        
        Args:
            images (np.ndarray): A 2D array (H, W) representing a single image or 
                                 a 3D array (N, H, W) representing N grayscale images.
            eps (float): A small constant added for numerical stability.
            
        Returns:
            np.ndarray: The averaged power spectrum (2D array).
        """
        # If a single image is provided, add a batch dimension.
        if images.ndim == 2:
            images = images[np.newaxis, ...]  # Shape becomes (1, H, W)
            
        # Compute FFT on batch in a vectorized manner.
        fft_images = np.fft.fft2(images, axes=(1, 2))
        fft_images_shifted = np.fft.fftshift(fft_images, axes=(1, 2))
        power = np.abs(fft_images_shifted) ** 2  # (N, H, W)
        avg_power_spectrum = np.mean(power, axis=0) + eps
        return avg_power_spectrum

    def compute_radial_power_spectrum(self, power_spectrum, num_bins=50):
        """
        Computes a 1D radial power spectrum by averaging the 2D power spectrum over
        concentric rings. Supports batch operation.
        
        Args:
            power_spectrum (np.ndarray): A 2D array (H, W) or 3D array (N, H, W) representing 
                                         the power spectrum(s).
            num_bins (int): The number of radial bins.
            
        Returns:
            tuple: (radii, radial_profile) where
                radii (np.ndarray): The center radius of each bin.
                radial_profile (np.ndarray): The average power in each radial bin (averaged over the batch if needed).
        """
        # If batch (3D array) then average over the batch.
        if power_spectrum.ndim == 3:
            ps = np.mean(power_spectrum, axis=0)
        elif power_spectrum.ndim == 2:
            ps = power_spectrum
        else:
            raise ValueError("power_spectrum must be a 2D or 3D array.")
            
        H, W = ps.shape
        center_y, center_x = H // 2, W // 2
        y, x = np.indices((H, W))
        r = np.sqrt((x - center_x)**2 + (y - center_y)**2).flatten()
        ps_flat = ps.flatten()
        
        r_max = r.max()
        bin_edges = np.linspace(0, r_max, num_bins+1)
        radial_profile = np.zeros(num_bins)
        radii = np.zeros(num_bins)
        
        for i in range(num_bins):
            # Find indices for the current radial bin
            inds = (r >= bin_edges[i]) & (r < bin_edges[i+1])
            if np.any(inds):
                radial_profile[i] = np.mean(ps_flat[inds])
            else:
                radial_profile[i] = 0
            radii[i] = (bin_edges[i] + bin_edges[i+1]) / 2
        return radii, radial_profile

    def compute_high_low_ratio(self, power_spectrum, low_radius, high_radius, eps=1e-10):
        """
        Computes the ratio of high-frequency energy to low-frequency energy.
        Supports batch input; for a batch, the ratio for each image is computed and then averaged.
        
        Args:
            power_spectrum (np.ndarray): A 2D or 3D power spectrum.
            low_radius (float): The maximum radius for the low-frequency band.
            high_radius (float): The minimum radius for the high-frequency band.
            eps (float): A small constant for numerical stability.
            
        Returns:
            float: The average high-to-low frequency energy ratio.
        """
        def ratio_for_ps(ps):
            H, W = ps.shape
            center_y, center_x = H // 2, W // 2
            y, x = np.indices((H, W))
            r = np.sqrt((x - center_x)**2 + (y - center_y)**2)
            low_mask = r <= low_radius
            high_mask = r >= high_radius
            low_energy = np.sum(ps[low_mask])
            high_energy = np.sum(ps[high_mask])
            return high_energy / (low_energy + eps)
        
        if power_spectrum.ndim == 2:
            return ratio_for_ps(power_spectrum)
        elif power_spectrum.ndim == 3:
            ratios = [ratio_for_ps(power_spectrum[i]) for i in range(power_spectrum.shape[0])]
            return np.mean(ratios)
        else:
            raise ValueError("power_spectrum must be a 2D or 3D array.")

    def compute_spectral_entropy(self, power_spectrum, eps=1e-10):
        """
        Computes the spectral entropy of the power spectrum. For batch input,
        computes the entropy per image and returns the average.
        
        Args:
            power_spectrum (np.ndarray): A 2D or 3D power spectrum.
            eps (float): A small constant to avoid log(0).
            
        Returns:
            float: The average spectral entropy.
        """
        def entropy_for_ps(ps):
            flat_power = ps.flatten() + eps
            flat_power /= np.sum(flat_power)
            return -np.sum(flat_power * np.log(flat_power))
        
        if power_spectrum.ndim == 2:
            return entropy_for_ps(power_spectrum)
        elif power_spectrum.ndim == 3:
            entropies = [entropy_for_ps(power_spectrum[i]) for i in range(power_spectrum.shape[0])]
            return np.mean(entropies)
        else:
            raise ValueError("power_spectrum must be a 2D or 3D array.")

    def compute_spectral_centroid(self, power_spectrum, dx=1.0, dy=1.0):
        """
        Computes the spectral centroid (the "center of mass" of the power spectrum).
        For batch input, computes the centroid for each image and returns the average.
        
        Args:
            power_spectrum (np.ndarray): A 2D or 3D power spectrum.
            dx (float): Sampling interval in the x-direction.
            dy (float): Sampling interval in the y-direction.
            
        Returns:
            float: The average spectral centroid.
        """
        def centroid_for_ps(ps):
            H, W = ps.shape
            center_y, center_x = H // 2, W // 2
            y, x = np.indices((H, W))
            # Convert indices to frequency coordinates
            freq_x = (x - center_x) / (W * dx)
            freq_y = (y - center_y) / (H * dy)
            r = np.sqrt(freq_x**2 + freq_y**2)
            total_power = np.sum(ps)
            return np.sum(r * ps) / (total_power + 1e-10)
        
        if power_spectrum.ndim == 2:
            return centroid_for_ps(power_spectrum)
        elif power_spectrum.ndim == 3:
            centroids = [centroid_for_ps(power_spectrum[i]) for i in range(power_spectrum.shape[0])]
            return np.mean(centroids)
        else:
            raise ValueError("power_spectrum must be a 2D or 3D array.")

    def compute_spectral_slope(self, power_spectrum, num_bins=14):
        """
        Computes the spectral slope by fitting a line to the log-log radial power spectrum.
        For a batch (3D input), the average power spectrum is computed first before fitting.
        
        Args:
            power_spectrum (np.ndarray): A 2D or 3D power spectrum.
            num_bins (int): Number of radial bins to use in the fitting.
            
        Returns:
            tuple: (slope, intercept) from the linear fit on a log-log scale.
        """
        # If batch input, average the power spectrum over the batch.
        if power_spectrum.ndim == 3:
            avg_ps = np.mean(power_spectrum, axis=0)
        elif power_spectrum.ndim == 2:
            avg_ps = power_spectrum
        else:
            raise ValueError("power_spectrum must be a 2D or 3D array.")
        
        radii, radial_profile = self.compute_radial_power_spectrum(avg_ps, num_bins=num_bins)
        eps = 1e-10
        log_radii = np.log(radii + eps)
        log_power = np.log(radial_profile + eps)
        coeffs = np.polyfit(log_radii, log_power, 1)
        slope, intercept = coeffs
        return slope, intercept
    
    def compute_modal_frequencies(self, images, num_bins=14):
        """
        Computes the dominant (modal) spatial frequencies of an image or batch of images.

        Args:
            images (np.ndarray): 2D array (H, W) or 3D array (N, H, W).
            num_bins (int): Number of radial bins for the profile.

        Returns:
            np.ndarray: Array of modal frequencies (bin centers) where the radial profile has local maxima.
        """
        # 1. Get the average 2D power spectrum
        avg_ps = self.compute_average_power_spectrum(images)

        # 2. Compute the radial profile
        radii, radial_profile = self.compute_radial_power_spectrum(avg_ps, num_bins=num_bins)

        # 3. Find local maxima in the 1D profile
        peaks = []
        for i in range(1, len(radial_profile) - 1):
            if radial_profile[i] > radial_profile[i-1] and radial_profile[i] > radial_profile[i+1]:
                peaks.append(i)

        # 4. Return the radii at those peak indices
        modal_freqs = radii[peaks]
        return modal_freqs
