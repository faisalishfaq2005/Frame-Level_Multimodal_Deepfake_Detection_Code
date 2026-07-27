import os
import torch
import torchaudio
import numpy as np

def check_audio_channels(audio_dir, num_samples=20, sample_rate=16000):
    """
    Analyze stereo channels in audio files to check if they contain similar or different content.
    
    Args:
        audio_dir (str): Path to audio directory (e.g., '/content/dataset/train/audio').
        num_samples (int): Number of audio files to analyze (10–20).
        sample_rate (int): Target sampling rate (default 16000 Hz, as in your dataset).
    
    Prints:
        For each file: filename, mono/stereo status, energy per channel, max amplitude per channel,
        and correlation between channels (if stereo).
    """
    # List FLAC files
    audio_files = [os.path.join(audio_dir, f) for f in os.listdir(audio_dir) if f.endswith('.flac')]
    audio_files = audio_files[:min(num_samples, len(audio_files))]
    if not audio_files:
        raise ValueError(f"No FLAC files found in {audio_dir}")
    
    print(f"Analyzing {len(audio_files)} audio files...")
    
    for f in audio_files:
        # Load audio
        waveform, sr = torchaudio.load(f)
        if sr != sample_rate:
            waveform = torchaudio.transforms.Resample(sr, sample_rate)(waveform)
        
        # Check if mono or stereo
        num_channels = waveform.shape[0]
        print(f"\nFile: {os.path.basename(f)}")
        print(f"Channels: {num_channels} ({'Stereo' if num_channels > 1 else 'Mono'})")
        
        if num_channels == 1:
            print("Mono file, no channel comparison needed.")
            continue
        
        # Compute energy (mean absolute amplitude) per channel
        energies = waveform.abs().mean(dim=1).tolist()  # [energy_ch0, energy_ch1, ...]
        print(f"Energy per channel: {energies}")
        
        # Compute max amplitude per channel
        max_amplitudes = waveform.abs().max(dim=1)[0].tolist()
        print(f"Max amplitude per channel: {max_amplitudes}")
        
        # Compute correlation between channels
        # Convert to numpy for correlation computation
        ch0 = waveform[0].numpy()
        ch1 = waveform[1].numpy()
        # Pearson correlation coefficient
        correlation = np.corrcoef(ch0, ch1)[0, 1]
        print(f"Correlation between channels: {correlation:.4f}")
        
        # Interpret differences
        energy_ratio = max(energies) / (min(energies) + 1e-8)  # Avoid division by zero
        print(f"Energy ratio (max/min): {energy_ratio:.2f}")
        if energy_ratio > 10:
            print("Warning: One channel is significantly quieter (possible silence or corruption).")
        if correlation < 0.5:
            print("Warning: Low correlation, channels may contain different content.")

# Example usage in Colab
audio_dir = 'Preprocessed_data_2/train/audio_files_per_vedio'  # Adjust to your path
check_audio_channels(audio_dir, num_samples=20)

