"""Signal quality metrics (used by tests/test_noise.py)."""
import numpy as np


def calculate_snr(clean_signal: np.ndarray, noisy_signal: np.ndarray) -> float:
    """Calculate Signal-to-Noise Ratio in dB."""
    noise = noisy_signal - clean_signal
    signal_power = np.mean(clean_signal ** 2)
    noise_power = np.mean(noise ** 2)

    if noise_power < 1e-10:
        return float('inf')

    return 10 * np.log10(signal_power / noise_power)


def calculate_rmse(clean_signal: np.ndarray, denoised_signal: np.ndarray) -> float:
    """Calculate Root Mean Square Error."""
    return np.sqrt(np.mean((clean_signal - denoised_signal) ** 2))
