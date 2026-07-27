import os
import csv

import numpy as np
from moviepy import VideoFileClip

import pandas as pd

# Paths
ROOT_DIR = "dataset/LAV-DF/train/"       # folder containing train/, test/, dev/
CSV_PATH = "final_train.csv"





def load_video(video_path):
    """
    moviepy is used here just to extract the raw waveform.
    """
    clip = VideoFileClip(video_path)
    
   
    

    # extract video info
    fps   = clip.fps
   
    duration = clip.duration
   
    frames_total = int(fps * duration)

    
   
    return clip,fps, frames_total, duration







def extract_and_save_frames( frames_total, fps, num_samples):
    """
    Returns a list of RGB tensors (C,H,W) *after MTCNN crop*
    AND a list of timestamps.
    """
    timestamps = []
    
    # Calculate exact time intervals (NOT frame-based)
    duration = frames_total / fps  # Actual video duration
    time_step = duration / num_samples  # Equal time intervals
    



    for i in range(num_samples):
        t = i * time_step  # Exact time position
        timestamps.append(t)
    return timestamps

    

   



n_samples=60
df =pd.DataFrame(columns=['file','timestamps'])
with open(CSV_PATH, "r") as f:
    reader = csv.DictReader(f)
    for row_idx, row in enumerate(reader):
        try:
            file_name=row['file']
            video_path = os.path.join(ROOT_DIR, row['file'])
            
            clip, fps, n_frames, duration = load_video(video_path)
           

            

            # 1) extract 40 frames (cropped) + timestamps
            timestamps=extract_and_save_frames(n_frames, fps, n_samples)
            df.loc[len(df)] = [file_name,timestamps]


            clip.close()

            if (row_idx+1) % 100 == 0:
                print(f"Processed {row_idx+1} videos")
        except :
            print(f"Error processing video {row_idx}:")
            last_row_values = df.iloc[-1].values
            df.loc[len(df)] = last_row_values


            
df.to_csv("train_timestamps.csv")


