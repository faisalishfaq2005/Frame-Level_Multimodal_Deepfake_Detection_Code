"""
Modal Preprocessing Script — Deepfake Detection
===============================================

Converts the raw loose-file dataset that is ALREADY on the `deepfake-data`
Modal volume into WebDataset `.tar` shards on a new `deepfake-shards` volume.

Why this exists
---------------
Training was GPU-starved because every batch decoded FLAC audio and rebuilt
mel spectrograms on CPU, and read hundreds of tiny JPG/FLAC files from a
network volume (random small-file access is slow). This script does all of
that ONCE, on a cheap CPU container, in-place on Modal (no download / re-upload),
and packs the result into large sequential shards.

What a shard contains
---------------------
Each `.tar` shard holds up to 256 *segments*. One segment (the training sample
unit) is stored as these members, grouped by a shared key:

    <key>.frame00.jpg ... <key>.frame09.jpg   raw JPG bytes (copied, not re-encoded)
    <key>.audio.npy                            precomputed mel [10,1,128,64] float16
    <key>.labels.npy                           [10] int64

Audio (FLAC decode -> resample -> normalize -> pre-emphasis -> mel -> log ->
pad/crop -> per-frame [-1,1] normalize) is computed here exactly as the old
training Dataset did, then stored as float16. At train time there is zero
torchaudio work — the loader just reads the array.

Run it (one-time, after the raw data is on the volume):
  modal volume create deepfake-shards
  modal run modal_preprocess.py
"""

import modal

app = modal.App("deepfake-preprocess")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")                       # needed by torchaudio/torchcodec for FLAC
    .pip_install(
        "torch",
        "torchaudio",
        "torchcodec",
        "webdataset",
        "pandas",
        "numpy",
    )
)

dataset_volume = modal.Volume.from_name("deepfake-data")
shards_volume  = modal.Volume.from_name("deepfake-shards", create_if_missing=True)

MOUNT_DIR = "/data"                            # where the deepfake-data volume is mounted
DATA_DIR  = "/data/Preprocessed_data_2"        # dataset root inside that volume
SHARD_DIR = "/shards"

# Videos per split — MUST match what modal_train_script.py expects.
SPLIT_VIDEOS  = {"train": 2000, "val": 75, "test": 150}
SEGMENT_SIZE  = 10
NUM_FRAMES    = 60
MAX_PER_SHARD = 256
NUM_WORKERS   = 24            # threads overlapping the many small network reads


@app.function(
    image=image,
    volumes={MOUNT_DIR: dataset_volume, SHARD_DIR: shards_volume},
    cpu=8.0,                 # CPU-only container — cheap
    timeout=28800,           # 8 hours hard cap (should finish far sooner)
)
def preprocess():
    import os
    import ast
    import io
    import json
    import glob
    import torch
    import torchaudio
    import torchaudio.transforms as T
    import torch.nn.functional as F
    import pandas as pd
    import numpy as np
    import webdataset as wds
    from concurrent.futures import ThreadPoolExecutor

    # Each thread does a tiny mel compute; keep torch single-threaded per call so
    # 24 python threads don't oversubscribe the cores. The win here is I/O overlap.
    torch.set_num_threads(1)

    # ── Audio params / normalization constants (identical to old training) ──
    audio_mean     = -7.423606647075582e-05
    audio_std      = 0.0388522247094952
    sample_rate    = 16000
    n_fft          = 512
    hop_length     = 160
    n_mels         = 128
    target_mel_len = 64
    pre_emphasis   = 0.97

    mel_transform = T.MelSpectrogram(
        sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length,
        n_mels=n_mels, f_max=sample_rate // 2,
    )

    def np_bytes(arr):
        buf = io.BytesIO()
        np.save(buf, arr)
        return buf.getvalue()

    counts = {}

    for split, n_vedios in SPLIT_VIDEOS.items():
        root       = os.path.join(DATA_DIR, split)
        audio_dir  = os.path.join(root, "audio_files_per_vedio")
        frames_dir = os.path.join(root, "image_frames")

        # ── timestamps ──
        df = pd.read_csv(os.path.join(root, f"{split}_timestamps.csv"))
        df["timestamps"] = df["timestamps"].apply(ast.literal_eval)
        base_to_ts = {}
        for _, row in df.iterrows():
            b = row["file"].split(".mp4")[0]
            base_to_ts[b] = row["timestamps"]

        # ── select videos (sorted -> deterministic, unlike old os.listdir order) ──
        audio_files = sorted(f for f in os.listdir(audio_dir) if f.endswith("_audio.flac"))
        audio_files = audio_files[:min(n_vedios, len(audio_files))]
        selected_bases = [f.split("_audio.flac")[0] for f in audio_files]
        selected_set   = set(selected_bases)

        # ── build (base, frame_idx) -> (filename, label) index (one listdir) ──
        frame_index = {}
        for fn in os.listdir(frames_dir):
            if not fn.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            stem, _ = os.path.splitext(fn)
            try:
                b, rest             = stem.rsplit("_frame_", 1)
                fidx_txt, label_txt = rest.rsplit("_", 1)
                fidx  = int(fidx_txt)
                label = int(label_txt)
            except ValueError:
                continue
            if b in selected_set:
                frame_index[(b, fidx)] = (fn, label)

        # ── clear any stale shards for this split ──
        for old in glob.glob(os.path.join(SHARD_DIR, f"{split}-*.tar")):
            os.remove(old)

        pattern            = os.path.join(SHARD_DIR, f"{split}-%06d.tar")
        segments_per_video = NUM_FRAMES // SEGMENT_SIZE

        # ── process one video -> list of segment records (runs in a worker thread) ──
        # Pure/read-only: reads files + computes mel, returns records. No shared writes,
        # so the many small network reads across videos overlap. The single ShardWriter
        # is fed only from the main thread below.
        def process_one(base):
            try:
                ts = base_to_ts.get(base)
                if ts is None:
                    return None
                # need every one of the 60 frames present, else skip the video
                if any((base, fidx) not in frame_index for fidx in range(NUM_FRAMES)):
                    return None

                waveform, sr = torchaudio.load(os.path.join(audio_dir, f"{base}_audio.flac"))

                # ── waveform prep (once per video) ──
                if sr != sample_rate:
                    waveform = T.Resample(sr, sample_rate)(waveform)
                waveform = waveform.mean(dim=0) if waveform.shape[0] > 1 else waveform.squeeze(0)

                if audio_std > 0:
                    waveform = (waveform - audio_mean) / audio_std
                else:
                    max_amp = waveform.abs().max()
                    if max_amp > 0:
                        waveform = waveform / max_amp

                if pre_emphasis > 0:
                    waveform = torch.cat([waveform[:1], waveform[1:] - pre_emphasis * waveform[:-1]])

                # ── per-frame audio intervals (once per video) ──
                avg_difference = sum([
                    ts[5]  - ts[4],  ts[15] - ts[14], ts[25] - ts[24],
                    ts[35] - ts[34], ts[45] - ts[44], ts[55] - ts[54],
                ]) / 6
                offset = (avg_difference / 2) - 0.01

                intervals = []
                for k in range(len(ts)):
                    start_ss = ts[k] - offset if k > 0 else ts[k]
                    end_ss   = ts[k] + offset if k < len(ts) - 1 else ts[k]
                    intervals.append((start_ss, end_ss))

                # ── build one record per segment ──
                records = []
                for seg in range(segments_per_video):
                    start  = seg * SEGMENT_SIZE
                    sample = {"__key__": f"{split}_{base}_s{seg}"}
                    mels, labels = [], []

                    for j, fidx in enumerate(range(start, start + SEGMENT_SIZE)):
                        fn, label = frame_index[(base, fidx)]

                        # copy raw JPG bytes (no decode, no re-encode)
                        with open(os.path.join(frames_dir, fn), "rb") as fh:
                            sample[f"frame{j:02d}.jpg"] = fh.read()

                        # mel for this frame's audio window
                        start_ss, end_ss = intervals[fidx]
                        seg_wav = waveform[int(max(0, start_ss * sample_rate)):int(end_ss * sample_rate)]
                        if seg_wav.size(0) < n_fft:
                            seg_wav = F.pad(seg_wav, (0, n_fft - seg_wav.size(0)))

                        mel = torch.log(mel_transform(seg_wav.unsqueeze(0)) + 1e-6)
                        t   = mel.shape[-1]
                        if t < target_mel_len:
                            mel = F.pad(mel, (0, target_mel_len - t))
                        elif t > target_mel_len:
                            mel = mel[:, :, :target_mel_len]

                        mn = mel.amin(dim=(-2, -1), keepdim=True)
                        mx = mel.amax(dim=(-2, -1), keepdim=True)
                        mel = (mel - mn) / (mx - mn + 1e-8) * 2 - 1

                        mels.append(mel)
                        labels.append(label)

                    sample["audio.npy"]  = np_bytes(torch.stack(mels).numpy().astype(np.float16))  # [10,1,128,64]
                    sample["labels.npy"] = np_bytes(np.asarray(labels, dtype=np.int64))            # [10]
                    records.append(sample)
                return records
            except Exception as e:
                print(f"  skip {base}: {e}", flush=True)
                return None

        n_segments = n_videos_done = n_skipped = 0
        with wds.ShardWriter(pattern, maxcount=MAX_PER_SHARD, encoder=False) as sink:
            with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
                # map preserves input order; results are consumed (and written) as they arrive
                for records in pool.map(process_one, selected_bases):
                    if records is None:
                        n_skipped += 1
                        continue
                    for sample in records:
                        sink.write(sample)
                        n_segments += 1
                    n_videos_done += 1
                    if n_videos_done % 100 == 0:
                        print(f"[{split}] {n_videos_done} videos -> {n_segments} segments", flush=True)

        counts[split] = n_segments
        print(f"[{split}] DONE: {n_videos_done} videos, {n_segments} segments, {n_skipped} skipped", flush=True)

    # ── write counts so training knows split sizes without len() ──
    with open(os.path.join(SHARD_DIR, "counts.json"), "w") as f:
        json.dump(counts, f)

    shards_volume.commit()
    print("All splits done:", counts)


@app.local_entrypoint()
def main():
    preprocess.remote()
