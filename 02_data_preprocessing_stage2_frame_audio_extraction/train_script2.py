import os
import csv
import cv2
import torch
import numpy as np
from moviepy import VideoFileClip
from torchvision.transforms import ToTensor
from torchaudio.transforms import MelSpectrogram
from mtcnn import MTCNN
import torch.nn.functional as F
from torchvision import transforms
import matplotlib.pyplot as plt
import soundfile as sf

# Paths
ROOT_DIR = "dataset/LAV-DF/train/"       # folder containing train/, test/, dev/
CSV_PATH = "final_train.csv"
AUDIO_SAVE_DIR="Preprocessed_data_2/train/audio_files_per_vedio"
VEDIO_SAVE_DIR="Preprocessed_data_2/train/image_frames"

os.makedirs(AUDIO_SAVE_DIR, exist_ok=True)
os.makedirs(VEDIO_SAVE_DIR,exist_ok=True)


# Instantiate MTCNN (face detector)
face_detector = MTCNN()


vedio_transform=transforms.Compose([
    ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])]
)

# Audio → mel
mel_transform = MelSpectrogram(sample_rate=16000,
                               n_fft=512,
                               hop_length=160,
                               n_mels=128)

def load_video_and_save_audio(video_path,audio_save_dir,file_name):
    """
    moviepy is used here just to extract the raw waveform.
    """
    clip = VideoFileClip(video_path)
    
   
    

    # extract video info
    fps   = clip.fps
   
    duration = clip.duration
   
    frames_total = int(fps * duration)

    # extract audio waveform (moviepy gives numpy array)
   
    # audio = clip.audio.to_soundarray(fps=16000)      # shape: [num_samples, 1]
    # waveform = torch.tensor(audio,dtype=torch.float32)     # [num_samples]

    # waveform=waveform.mean(dim=1)         
    # waveform = torch.cat([waveform[:1], waveform[1:] - 0.97 * waveform[:-1]])



    audio_filename = f"{file_name}_audio.flac"
    audio_path = os.path.join(audio_save_dir, audio_filename)
    clip.audio.write_audiofile(audio_path)
    # sf.write(audio_path, audio_numpy, 16000)
   
    


    return clip, fps, frames_total, duration


def find_fake_periods(vedio_frames_time_stamps, fake_periods):
    labels=[]
    n_f_lists=len(fake_periods)
        
    for s in vedio_frames_time_stamps:
        check=0
        for i in range(n_f_lists):
            f_list=fake_periods[i]
            if s>=f_list[0] and s<=f_list[1]:
                check=1
                break
        if check==1:
            labels.append(1)
        else:
            labels.append(0)
    return labels


def extract_and_save_frames(clip, frames_total, fps, num_samples,file_name,vedio_save_dir,fake_periods):
    """
    Returns a list of RGB tensors (C,H,W) *after MTCNN crop*
    AND a list of timestamps.
    """
    frames = []
    timestamps = []
    
    # Calculate exact time intervals (NOT frame-based)
    duration = frames_total / fps  # Actual video duration
    time_step = duration / num_samples  # Equal time intervals
    



    for i in range(num_samples):
        t = i * time_step  # Exact time position
        
        try:
            frame = clip.get_frame(t)  # np array (H,W,3)
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            
            # Convert to RGB for MTCNN
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            # --- crop face with MTCNN ---
            results = face_detector.detect_faces(frame_rgb)
            if results:
                x, y, w, h = results[0]['box']
                # Ensure coordinates are within bounds
                
                x, y = max(0, x), max(0, y) 
                w, h = min(w, frame_rgb.shape[1] - x), min(h, frame_rgb.shape[0] - y)
                face = frame_rgb[y:y+h, x:x+w]

            else:
                face = frame_rgb  # fallback

            face = cv2.resize(face, (224, 224))
            frames.append(face)
            timestamps.append(t)
            
        except Exception as e:
            print(f"Error extracting frame at time {t}: {e}")
            # Add placeholder or skip based on your needs
            continue
    labels=find_fake_periods(timestamps,fake_periods)

    for i in range(num_samples):
        label=labels[i]
        save_face=frames[i]
        frame_filename=f"{file_name}_frame_{i}_{label}.jpg"
        final_filename=os.path.join(vedio_save_dir, frame_filename)
        cv2.imwrite(final_filename, cv2.cvtColor(save_face, cv2.COLOR_RGB2BGR))


   



n_samples=60
with open(CSV_PATH, "r") as f:
    reader = csv.DictReader(f)
    for row_idx, row in enumerate(reader):
        try:
            file_name=f"{os.path.splitext(row['file'])[0]}"
            video_path = os.path.join(ROOT_DIR, row['file'])
            fake_periods = eval(row['fake_periods'])
        
            clip, fps, n_frames, duration = load_video_and_save_audio(video_path,AUDIO_SAVE_DIR,file_name)

            

            # 1) extract 40 frames (cropped) + timestamps
            extract_and_save_frames(clip, n_frames, fps, n_samples,file_name,VEDIO_SAVE_DIR,fake_periods)
        

            clip.close()

            if (row_idx+1) % 100 == 0:
                print(f"Processed {row_idx+1} videos")
        except :
            print(f"Error processing video {row_idx}:")

            # --- Handle by duplicating last 5 .pt files ---
            frame_files = [f for f in os.listdir(VEDIO_SAVE_DIR) if f.endswith(".jpg")]
            if len(pt_files) >= 60:
                pt_files = sorted(pt_files, key=lambda f: os.path.getmtime(os.path.join(VEDIO_SAVE_DIR, f)))
                last_60 = pt_files[-60:]

                for i, f in enumerate(last_60):
                    old_path = os.path.join(VEDIO_SAVE_DIR, f)
                    image = cv2.imread(old_path)  # load existing tensor dict

                    # make new name based on row_idx and copy index
                    
                    new_name=f"{os.path.splitext(row['file'])[0]}_frame_{i}_{label[-1]}.jpg"
                    new_path = os.path.join(VEDIO_SAVE_DIR, new_name)
                    

                    cv2.imwrite(new_path, image)
                    print(f"Saved replacement frame file {new_path}")
            else:
                print("Not enough frames files exist yet to copy from.")

            audio_files = [f for f in os.listdir(AUDIO_SAVE_DIR) if f.endswith(".flac")]
            if len(pt_files) >= 1:
                pt_files = sorted(pt_files, key=lambda f: os.path.getmtime(os.path.join(VEDIO_SAVE_DIR, f)))
                last_1 = pt_files[-1:]

                
                old_path = os.path.join(AUDIO_SAVE_DIR, last_1)
                audio_data, samplerate = sf.read(old_path)

                    # make new name based on row_idx and copy index
                label=old_path.split("_")
                new_name=f"{os.path.splitext(row['file'])[0]}_audio.flac"
                new_path = os.path.join(AUDIO_SAVE_DIR, new_name)
                    

                sf.write(new_path, audio_data, samplerate)
                print(f"Saved replacement audio file {new_path}")
            else:
                print("Not enough audio files exist yet to copy from.")

            



#change the audio segment thing from one audio tensor per segment to N
# change normalization
# look if all things are working properly
#decide btw no of vedios and no of frames per vedio
#idea you can explore instead of taking the face detected by mtcnn as it is increase the dimensions a little bit as it zooms too much


# in stereo to mono instead of averaging channels you can pick the loudest channel if any channel is very qquit because thne avg can hurt the overall voice