# src.utils.training_functions.py

import torch

from src.utils.schedule import get_default_device, generate_blended_noise_complex

device = get_default_device()


# formula (4) in the DDPM paper - original white noise version
def assemble_input(x0, t, alphas_bar):
    """
    Assemble noisy input using standard white Gaussian noise.
    
    Args:
        x0: Clean data, shape (T*BS, dim)
        t: Timesteps, shape (T*BS,)
        alphas_bar: Cumulative alpha schedule
    
    Returns:
        noisy_image: Noised data, shape (T*BS, dim)
    """
    # shape: (T*BS)
    alphas_bar_batch = alphas_bar[t]

    # shape: (T*BS, dim)
    avgs = torch.sqrt(alphas_bar_batch).unsqueeze(1).repeat(1, x0.shape[-1]) * x0

    # shape: (T*BS, dim) - white Gaussian noise
    fluct = torch.sqrt((1 - alphas_bar_batch)).unsqueeze(1).repeat(1, x0.shape[-1]) * \
            torch.view_as_complex(torch.randn(x0.shape[0], x0.shape[1], 2, device=device))

    # shape: (T*BS, dim)
    noisy_image = avgs + fluct

    return noisy_image


# formula (4) in the DDPM paper - with blended white/blue noise
def assemble_input_blended(x0, t, alphas_bar, T, L_chol,
                           gamma_start=0.0, gamma_end=3.0, gamma_tau=0.2):
    """
    Assemble noisy input using blended white and blue (correlated) noise.
    
    The blend ratio is controlled by gamma(t):
    - Early timesteps (small t): more blue noise for better structure
    - Late timesteps (large t): more white noise for fine details
    
    Args:
        x0: Clean data, shape (T*BS, dim)
        t: Timesteps, shape (T*BS,)
        alphas_bar: Cumulative alpha schedule
        T: Total number of diffusion steps
        L_chol: Cholesky factor for blue noise covariance, shape (dim, dim)
        gamma_start: Gamma schedule start value
        gamma_end: Gamma schedule end value
        gamma_tau: Gamma schedule exponent
    
    Returns:
        noisy_image: Noised data with blended noise, shape (T*BS, dim)
    """
    batch_size = x0.shape[0]
    dim = x0.shape[-1]
    
    # shape: (T*BS)
    alphas_bar_batch = alphas_bar[t]

    # shape: (T*BS, dim)
    avgs = torch.sqrt(alphas_bar_batch).unsqueeze(1).repeat(1, dim) * x0

    # Generate blended complex noise
    # shape: (T*BS, dim)
    blended_noise = generate_blended_noise_complex(
        batch_size, dim, t, T, L_chol, device,
        gamma_start, gamma_end, gamma_tau
    )
    
    # Scale noise by sqrt(1 - alpha_bar)
    # shape: (T*BS, dim)
    fluct = torch.sqrt((1 - alphas_bar_batch)).unsqueeze(1).repeat(1, dim) * blended_noise

    # shape: (T*BS, dim)
    noisy_image = avgs + fluct

    return noisy_image


# formula (7) in the DDPM paper
def assemble_mu_tilde(x0, xt, t, alphas_bar, betas):
    """
    Compute the posterior mean mu_tilde for the reverse process.
    
    Args:
        x0: Clean data, shape (T*BS, dim)
        xt: Noised data, shape (T*BS, dim)
        t: Timesteps, shape (T*BS,)
        alphas_bar: Cumulative alpha schedule
        betas: Beta schedule
    
    Returns:
        mu_tilde: Posterior mean, shape (T*BS, dim)
    """
    # shape: (T*BS)
    coeff_left = torch.sqrt(alphas_bar[t-1]) * betas[t] / (1 - alphas_bar[t])
    
    # shape: (T*BS)
    coeff_right = torch.sqrt(1 - betas[t]) * (1 - alphas_bar[t-1]) / (1 - alphas_bar[t])

    return coeff_left.unsqueeze(1).repeat(1, x0.shape[-1]) * x0 + \
           coeff_right.unsqueeze(1).repeat(1, x0.shape[-1]) * xt
