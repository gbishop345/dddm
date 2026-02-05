# src.utils.schedule.py

import os
import torch
import numpy as np


def get_default_device():
    """
    Prefer CUDA, but safely fall back to CPU if CUDA is unavailable or the build is CPU-only.
    """
    try:
        if torch.cuda.is_available() and torch.version.cuda is not None:
            return torch.device("cuda")
    except Exception:
        # Any CUDA initialization issue -> use CPU
        pass
    return torch.device("cpu")


# get torch device
device = get_default_device()

# helper functions
def f(t, T, s=0.0001):
    return np.cos((np.pi * (t / T + s)) / (2 * (1 + s))) ** 2

def g(t, T):
    return f(t, T) / f(0, T)

def h(t, T):
    return 1 - (g(t, T)) / (g(t - 1, T))

def make_schedule(beta0, betaT, T, schedule, schedule_exponent, device):

    if schedule == 'linear': betas = np.insert(np.linspace(beta0, betaT, T+1), 0, 0)
    elif schedule == 'cosine': betas = np.clip(h(np.linspace(0, T, T+1)**schedule_exponent, T), 0., 0.999)

    alphas_bar = np.cumprod(1-betas)

    return torch.tensor(betas).float().to(device), torch.tensor(alphas_bar).float().to(device)


# =============================================================================
# Blue Noise / Correlated Noise Utilities
# =============================================================================

def load_cholesky_matrix(chol_path, device):
    """
    Load precomputed Cholesky factor for blue noise generation.
    
    Args:
        chol_path: Path to the .pt file containing the Cholesky factor
        device: torch device to load the matrix to
    
    Returns:
        L_chol: Cholesky factor tensor of shape (D, D) where D = img_height * img_width
    """
    if not os.path.exists(chol_path):
        raise FileNotFoundError(
            f"Cholesky matrix not found at '{chol_path}'. "
            "Please run gen_bn.py first to generate it."
        )
    L_chol = torch.load(chol_path, map_location=device)
    print(f"[INFO] Loaded Cholesky factor from '{chol_path}' with shape {L_chol.shape}")
    return L_chol


def get_gamma(t, T, gamma_start=0.0, gamma_end=3.0, gamma_tau=0.2):
    """
    Compute gamma(t) for blending white and blue noise.
    
    gamma(t) = sigmoid(gamma_start + (gamma_end - gamma_start) * (t/T)^gamma_tau)
    
    At t=0 (early diffusion): gamma is low -> more blue noise (correlated)
    At t=T (late diffusion): gamma is high -> more white noise (uncorrelated)
    
    Args:
        t: Current timestep tensor of shape (B,) or scalar
        T: Total number of diffusion steps
        gamma_start: Starting value for sigmoid input (default 0.0)
        gamma_end: Ending value for sigmoid input (default 3.0)  
        gamma_tau: Exponent controlling the schedule shape (default 0.2)
    
    Returns:
        gamma: Blending coefficient tensor, same shape as t
    """
    t_normalized = t.float() / T
    x = gamma_start + (gamma_end - gamma_start) * (t_normalized ** gamma_tau)
    gamma = torch.sigmoid(x)
    return gamma


def generate_correlated_noise(batch_size, dim, L_chol, device):
    """
    Generate correlated (blue) noise using Cholesky decomposition.
    
    Args:
        batch_size: Number of samples to generate
        dim: Dimension of each sample (should match L_chol size)
        L_chol: Cholesky factor of covariance matrix, shape (D, D)
        device: torch device
    
    Returns:
        correlated_noise: Tensor of shape (batch_size, dim) with blue noise characteristics
    """
    # Generate standard white noise
    z = torch.randn(batch_size, dim, device=device)
    # Transform to correlated noise: z @ L^T gives samples with covariance L @ L^T
    correlated = z @ L_chol.T
    return correlated


def generate_blended_noise(batch_size, dim, t, T, L_chol, device,
                           gamma_start=0.0, gamma_end=3.0, gamma_tau=0.2):
    """
    Generate noise that blends white and blue (correlated) noise based on timestep.
    
    Args:
        batch_size: Number of samples
        dim: Dimension of each sample  
        t: Timestep tensor of shape (batch_size,)
        T: Total diffusion steps
        L_chol: Cholesky factor for blue noise, shape (dim, dim)
        device: torch device
        gamma_start, gamma_end, gamma_tau: Gamma schedule parameters
    
    Returns:
        blended_noise: Tensor of shape (batch_size, dim)
    """
    # Generate white noise
    noise_white = torch.randn(batch_size, dim, device=device)
    
    # Generate blue (correlated) noise
    noise_blue = generate_correlated_noise(batch_size, dim, L_chol, device)
    
    # Compute gamma(t) for each sample
    gamma = get_gamma(t, T, gamma_start, gamma_end, gamma_tau)
    
    # Reshape gamma for broadcasting: (batch_size,) -> (batch_size, 1)
    gamma = gamma.view(-1, 1)
    
    # Blend: gamma * white + (1 - gamma) * blue
    blended = gamma * noise_white + (1.0 - gamma) * noise_blue
    
    return blended


def generate_blended_noise_complex(batch_size, dim, t, T, L_chol, device,
                                   gamma_start=0.0, gamma_end=3.0, gamma_tau=0.2):
    """
    Generate complex-valued blended noise for quantum states.
    
    Args:
        batch_size: Number of samples
        dim: Dimension of each sample (number of amplitudes)
        t: Timestep tensor of shape (batch_size,)
        T: Total diffusion steps
        L_chol: Cholesky factor for blue noise, shape (dim, dim)
        device: torch device
        gamma_start, gamma_end, gamma_tau: Gamma schedule parameters
    
    Returns:
        blended_noise_complex: Complex tensor of shape (batch_size, dim)
    """
    # Generate blended noise for real and imaginary parts separately
    real_part = generate_blended_noise(
        batch_size, dim, t, T, L_chol, device, gamma_start, gamma_end, gamma_tau
    )
    imag_part = generate_blended_noise(
        batch_size, dim, t, T, L_chol, device, gamma_start, gamma_end, gamma_tau
    )
    
    # Combine into complex tensor
    blended_complex = torch.complex(real_part, imag_part)
    
    return blended_complex
