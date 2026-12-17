# -*- coding: utf-8 -*-

from pathlib import Path
import numpy as np
from scipy.io import wavfile


def generate_white_noise_wavs(
    n_files: int,
    duration_sec: float = 180.0,  # 3 minutes
    sample_rate: int = 44100,
    std_dev: float = 0.2,
    output_dir: str = "sounds_white-noise",
    seed: int = 42,
):
    """Generates N WAV files of Gaussian white noise.

    Args:
        n_files: Number of WAV files to generate.
        duration_sec: Length of each audio file in seconds (default: 180s = 3
          mins).
        sample_rate: Sampling frequency in Hz (default: 44100 Hz).
        std_dev: Standard deviation of the Gaussian noise (0.1 to 0.25 avoids
          clipping).
        output_dir: Folder where the WAV files will be saved.
        seed: Random seed for reproducibility (set to None for non-deterministic
          runs).
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    num_samples = int(duration_sec * sample_rate)

    for i in range(1, n_files + 1):
        # Generate zero-mean Gaussian white noise
        noise = rng.normal(loc=0.0, scale=std_dev, size=num_samples)

        # Clip values strictly to [-1.0, 1.0] to prevent integer overflow/wrap-around
        noise = np.clip(noise, -1.0, 1.0)

        # Convert float64 [-1.0, 1.0] to 16-bit PCM integer format
        audio_int16 = np.int16(noise * 32767)

        filename = out_path / f"white_noise_{i:03d}.wav"
        wavfile.write(filename, sample_rate, audio_int16)

    print(
        f"Successfully generated {n_files} files ({duration_sec}s each) in"
        f" '{out_path}/'"
    )


if __name__ == "__main__":
    N = 10  # Number of files to generate
    generate_white_noise_wavs(n_files=N)