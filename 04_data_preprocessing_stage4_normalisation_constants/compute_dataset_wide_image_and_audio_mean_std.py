import os
import numpy as np
from PIL import Image
import torchaudio
import pandas as pd


def compute_dataset_stats(frames_dir, audio_dir, num_frame_samples=10000, num_audio_samples=500):
    """
    Compute mean and std for images and audio waveforms in the dataset.
    
    Args:
        frames_dir (str): Path to frames directory (e.g., 'dataset/train/frames').
        audio_dir (str): Path to audio directory (e.g., 'dataset/train/audio').
        num_frame_samples (int): Number of images to sample.
        num_audio_samples (int): Number of audio files to sample.
    
    Returns:
        tuple: (image_mean, image_std, audio_mean, audio_std) as lists/scalars.
    """
    # Image stats
    image_means, image_stds = [], []
    frame_files = [os.path.join(frames_dir, f) for f in os.listdir(frames_dir) if f.endswith('.jpg')]
    frame_files = frame_files[:min(num_frame_samples, len(frame_files))]
    if not frame_files:
        raise ValueError(f"No images found in {frames_dir}")
    
    for f in frame_files:
        img = np.array(Image.open(f).convert('RGB')) / 255.0  # [H, W, 3], [0, 1]
        image_means.append(img.mean(axis=(0, 1)))  # Mean per channel
        image_stds.append(img.std(axis=(0, 1)))   # Std per channel
    
    image_mean = np.mean(image_means, axis=0).tolist()  # [R, G, B]
    image_std = np.mean(image_stds, axis=0).tolist()    # [R, G, B]
    
    print("frame files done")
    # Audio stats
    audio_means, audio_stds = [], []
    audio_files = [os.path.join(audio_dir, f) for f in os.listdir(audio_dir) if f.endswith('.flac')]
    audio_files = audio_files[:min(num_audio_samples, len(audio_files))]
    if not audio_files:
        raise ValueError(f"No audio files found in {audio_dir}")
    
    for f in audio_files:
        waveform, sr = torchaudio.load(f)
        if sr != 16000:
            waveform = torchaudio.transforms.Resample(sr, 16000)(waveform)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0)  # Mono
        else:
            waveform = waveform.squeeze(0)
        audio_means.append(waveform.mean().item())
        audio_stds.append(waveform.std().item())
    
    audio_mean = np.mean(audio_means).item()  # Scalar
    audio_std = np.mean(audio_stds).item()    # Scalar
    
    print(f"Image Mean: {image_mean}, Image Std: {image_std}")
    print(f"Audio Mean: {audio_mean}, Audio Std: {audio_std}")
    return image_mean, image_std, audio_mean, audio_std

# Example usage in Colab
AUDIO_SAVE_DIR="Preprocessed_data_2/train/audio_files_per_vedio"
VEDIO_SAVE_DIR="Preprocessed_data_2/train/image_frames"

image_mean, image_std, audio_mean, audio_std = compute_dataset_stats(
    frames_dir=VEDIO_SAVE_DIR,
    audio_dir=AUDIO_SAVE_DIR,
    num_frame_samples=240000,
    num_audio_samples=4000
)


df=pd.DataFrame(columns=['image_mean','image_std','audio_mean','audio_std'])
df.loc[len(df)]=[image_mean,image_std,audio_mean,audio_std]
df.to_csv('datasets_stats3.csv')