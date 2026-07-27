# Frame-Level Multimodal Deepfake Detection Using Bidirectional Cross-Attention and Temporal Transformer

Code, trained weights and result files accompanying the paper.

The model takes a segment of 10 consecutive video frames and their 10 aligned
audio windows, fuses the two modalities with a bidirectional cross-attention
block, models the fused sequence with a temporal transformer, and emits one
real/fake decision **per frame**, so manipulated spans can be localised in time
rather than the whole video receiving a single label.

Everything here is organised as a pipeline. Each numbered folder is one stage,
and the stages must be run in order — each one consumes the output of the
previous one.

---

## Contents

```
CodeFilesModelWeights/
│
├── 00_metadata/                                          Build the metadata table
│   └── build_metadata_csv.py
│
├── 01_data_preprocessing_stage1_split_selection/         Choose which videos are used
│   ├── scripting.ipynb
│   ├── final_train.csv
│   ├── final_test.csv
│   └── final_val.csv
│
├── 02_data_preprocessing_stage2_frame_audio_extraction/  Frames, faces, audio, labels
│   ├── train_script2.py
│   ├── test_script.py
│   └── val_script.py
│
├── 03_data_preprocessing_stage3_timestamps/              Per-frame timestamps
│   ├── load_train_timestamps.py
│   ├── load_test_timestamps.py
│   └── load_val_timestamps.py
│
├── 04_data_preprocessing_stage4_normalisation_constants/ Dataset-wide mean / std
│   ├── compute_dataset_wide_image_and_audio_mean_std.py
│   └── stereo_channels_check.py
│
├── 05_data_preprocessing_stage5_spectrograms_and_shards/ Log-Mel + WebDataset shards
│   └── modal_preprocess.py
│
├── 06_training/                                          Full model + ablation
│   ├── modal_train_script.py
│   └── modal_train_notransformer.py
│
├── 07_evaluation/                                        Frame-level metrics
│   ├── modal_evaluate.py
│   ├── modal_evaluate_notransformer.py
│   └── evaluation_results.txt
│
├── 08_attention_analysis/                                Attention dispersion study
│   ├── modal_attention_extract.py
│   ├── visualize_attention.py
│   └── attention_data.npz
│
├── 09_model_weights/                                     Trained checkpoints
│   ├── best_model.pth
│   └── best_model_notransformer.pth
│
├── README.md
└── LICENSE
```

> **A note on paths.** The scripts were written and run as a flat set of files,
> so they refer to their inputs and outputs by bare relative names
> (`final_train.csv`, `train_timestamps.csv`, …) resolved against the current
> working directory. The folders above group them for readability and do not
> change that behaviour: run each script from a working directory that holds its
> inputs, or edit the `CSV_PATH` / path constants at the top of the file. Every
> such constant is declared in the first ~20 lines of the script it belongs to.

---

## Prerequisites

**Data.** The LAV-DF corpus (Cai et al., 2022) and its `metadata.min.json`,
expected at `dataset/LAV-DF/` with the release's `train/`, `test/` and `dev/`
subfolders.

**Stages 0–4** run locally on CPU:

```
pip install pandas numpy opencv-python moviepy mtcnn torch torchaudio torchvision soundfile Pillow
```

**Stages 5–8** run on [Modal](https://modal.com). One-time setup:

```bash
pip install modal
modal setup
modal secret create wandb-secret WANDB_API_KEY=<your_key>
modal volume create deepfake-data          # upload the extracted frames/audio here
modal volume create deepfake-shards
modal volume create deepfake-checkpoints
```

Stage 8's plotting step (`visualize_attention.py`) runs locally:

```
pip install numpy matplotlib seaborn pandas scipy scikit-learn
```

---

## Pipeline

### Stage 0 — Build the metadata table

📁 `00_metadata/`

**`build_metadata_csv.py`**

Reads the LAV-DF release metadata (`metadata.min.json`) and flattens it into one
row per video.

- **Out:** `output_data.csv` — 136,304 rows with `file`, `n_fakes`,
  `fake_periods`, `duration`, `split`, and per-video frame/audio counts.

```bash
python 00_metadata/build_metadata_csv.py
```

---

### Stage 1 — Select the video splits

📁 `01_data_preprocessing_stage1_split_selection/`

**`scripting.ipynb`** (cells 0–26; later cells are scratch work and can be
ignored)

Partitions `output_data.csv` by the LAV-DF split prefix (`train/`, `test/`,
`dev/`), then applies two filters:

1. **Keep only manipulated videos** (`n_fakes != 0`). Every retained video
   therefore contributes both genuine and manipulated frames, which is what the
   frame-level task requires.
2. **Sample at uniform intervals** — `df.iloc[::interval].head(N)` with
   `interval = len(filtered) // N` — giving an evenly spread candidate set
   rather than a contiguous block of the corpus.

- **Out:** `final_train.csv` (4,000 videos), `final_test.csv` (200),
  `final_val.csv` (150).

These three CSVs are included here, so Stage 1 does not need to be re-run to
reproduce the exact splits — they fully determine which videos were used.

> Of these candidates, Stage 5 uses the first **2,000 / 150 / 75** in sorted
> filename order. The test split of 150 videos × 60 frames is what produces the
> 9,000 frame-level decisions reported in the paper.

---

### Stage 2 — Extract frames, faces, audio and labels

📁 `02_data_preprocessing_stage2_frame_audio_extraction/`

**`train_script2.py`**, **`test_script.py`**, **`val_script.py`**
(identical except for input/output paths)

For every video listed in the corresponding `final_*.csv`:

- Load the clip with MoviePy and write its audio track to
  `{video_id}_audio.flac`.
- Compute `time_step = duration / 60` and sample **60 evenly spaced
  timestamps**.
- At each timestamp, run **MTCNN** face detection and crop the first detected
  face; if no face is found, fall back to the full frame. Resize to 224×224.
- Label each timestamp with `overlaps_fake_period()`, which marks a frame `1`
  when its timestamp falls inside any annotated `fake_periods` interval and `0`
  otherwise.
- Save each frame as `{video_id}_frame_{index}_{label}.jpg` — the label is
  encoded in the filename and read back in Stage 5.

- **Out:** `Preprocessed_data_2/{split}/image_frames/` and
  `Preprocessed_data_2/{split}/audio_files_per_vedio/`

Each script reads its split list from Stage 1 (`CSV_PATH` at the top of the
file); point it at the matching `01_.../final_*.csv`.

```bash
python 02_data_preprocessing_stage2_frame_audio_extraction/train_script2.py
python 02_data_preprocessing_stage2_frame_audio_extraction/test_script.py
python 02_data_preprocessing_stage2_frame_audio_extraction/val_script.py
```

---

### Stage 3 — Record frame timestamps

📁 `03_data_preprocessing_stage3_timestamps/`

**`load_train_timestamps.py`**, **`load_test_timestamps.py`**,
**`load_val_timestamps.py`**

Recomputes the same 60 timestamps per video and stores them in a table. Stage 5
needs these to cut each frame's audio window. Like Stage 2, each script reads its
split list from Stage 1 via `CSV_PATH`.

- **Out:** `train_timestamps.csv`, `test_timestamps.csv`, `val_timestamps.csv`
  — one row per video, holding the list of 60 timestamps.

```bash
python 03_data_preprocessing_stage3_timestamps/load_train_timestamps.py
python 03_data_preprocessing_stage3_timestamps/load_test_timestamps.py
python 03_data_preprocessing_stage3_timestamps/load_val_timestamps.py
```

---

### Stage 4 — Dataset-wide normalisation constants

📁 `04_data_preprocessing_stage4_normalisation_constants/`

**`compute_dataset_wide_image_and_audio_mean_std.py`**

Derives the normalisation constants from this dataset rather than using ImageNet
defaults. It averages the per-image channel means and the per-image channel
standard deviations over all 240,000 training frames, and the per-file waveform
mean and standard deviation over all 4,000 training audio files.

The resulting values are hard-coded into the later stages — but into *different*
stages, because the two modalities are normalised at different points. Stage 5
copies the JPGs through as raw bytes without decoding them, so image
normalisation happens only at load time in Stages 6–8:

**Audio — used in Stage 5 (`modal_preprocess.py`), applied to the waveform
before pre-emphasis:**

```python
audio_mean = -7.423606647075582e-05
audio_std  =  0.0388522247094952
```

**Image — used in Stages 6–8 (both training scripts, both evaluation scripts
and the attention extractor), applied to each decoded frame:**

```python
image_mean = [0.5516350130830051, 0.3650281895613329, 0.32809182228818917]
image_std  = [0.17502824654238852, 0.13733591690604727, 0.1329755471196163]
```

All four values correspond to the final run of this script (`datasets_stats3.csv`).

**`stereo_channels_check.py`** is a one-off diagnostic that inspects channel
energy and inter-channel correlation, used to confirm that averaging
multi-channel audio to mono does not discard content.

---

### Stage 5 — Spectrograms and shard packing

📁 `05_data_preprocessing_stage5_spectrograms_and_shards/`

**`modal_preprocess.py`** (CPU container, 8 cores)

Takes the first **2,000 / 150 / 75** videos per split in sorted order and packs
everything into sequential WebDataset `.tar` shards, so training does no audio
work at runtime.

Audio processing per frame:

| Step | Value |
|---|---|
| Resample / mono | 16 kHz, channels averaged |
| Normalise | dataset-wide `audio_mean` / `audio_std` |
| Pre-emphasis | `y[t] = x[t] − 0.97·x[t−1]` |
| Window | centred on the frame timestamp, half-width `avg_frame_gap/2 − 0.01` s; the first and last frame of each video use a one-sided window |
| STFT | `n_fft=512` (32 ms), `hop_length=160` (10 ms) |
| Mel | 128 bands, 0–8 kHz |
| Log | `log(mel + 1e-6)` |
| Length | pad or truncate to 64 frames |
| Scale | per-spectrogram min–max to `[-1, 1]`, stored as float16 |

Each shard holds up to 256 segments; one segment is
`frame00.jpg … frame09.jpg` + `audio.npy` `[10,1,128,64]` + `labels.npy` `[10]`.

- **Out:** `{split}-%06d.tar` shards and `counts.json` on the
  `deepfake-shards` volume.

```bash
modal run 05_data_preprocessing_stage5_spectrograms_and_shards/modal_preprocess.py
```

---

### Stage 6 — Training

📁 `06_training/`

**`modal_train_script.py`** — the full model (A10G GPU)

Architecture:

| Component | Detail |
|---|---|
| Visual encoder | EfficientNet-B1 (`IMAGENET1K_V2`) → avgpool → Linear(1280→768), dropout 0.1 |
| Audio encoder | Conv2d(1→32)→BN→ReLU→MaxPool2d(2), Conv2d(32→64)→BN→ReLU→MaxPool2d(2), Conv2d(64→128)→BN→ReLU→AdaptiveAvgPool2d(1), then Linear(128→768), dropout 0.2 |
| Cross-attention | Two `MultiheadAttention` blocks (768-d, 4 heads, dropout 0.1): video→audio and audio→video, each preceded by LayerNorm; outputs concatenated and projected 1536→768 |
| Temporal transformer | Sinusoidal positional encoding + 2 `TransformerEncoderLayer` (768-d, 4 heads, FFN 3072, dropout 0.2) |
| Head | Linear(768→1) per frame, dropout 0.3 |

Training: `BCEWithLogitsLoss`, AdamW (lr `1e-4`, weight decay `1e-5`),
`ReduceLROnPlateau` (factor 0.5, patience 2), batch size 32, up to 7 epochs,
mixed precision, early stopping on validation loss (patience 3,
`min_delta=1e-4`). The best-validation-loss checkpoint is kept.

**`modal_train_notransformer.py`** — the ablation

Identical in every respect except that the temporal transformer is replaced by a
per-frame linear head (`FrameClassifier`), removing all temporal mixing between
frames. The same `Linear(768,1)` and `Dropout(0.3)` are retained, so the only
difference is the positional encoding plus the two self-attention layers. All
artifacts are tagged `notransformer`.

```bash
modal run --detach 06_training/modal_train_script.py
modal run --detach 06_training/modal_train_notransformer.py
```

---

### Stage 7 — Evaluation

📁 `07_evaluation/`

**`modal_evaluate.py`** and **`modal_evaluate_notransformer.py`**

Run the trained checkpoints over the test shards and report frame-level metrics
at threshold 0.5: accuracy, precision/recall/F1 for the manipulated class,
specificity, macro averages, ROC-AUC, PR-AUC and the confusion matrix.

```bash
modal run 07_evaluation/modal_evaluate.py
modal run 07_evaluation/modal_evaluate_notransformer.py
```

**`evaluation_results.txt`** holds the output of both runs. Headline numbers on
9,000 test frames (8,104 genuine / 896 manipulated):

| Metric | Full model | No temporal transformer |
|---|---|---|
| Accuracy | 0.947 | 0.933 |
| Precision (fake) | 0.730 | 0.704 |
| Recall (fake) | 0.742 | 0.571 |
| F1 (fake) | 0.736 | 0.631 |
| Specificity | 0.970 | 0.973 |
| Macro F1 | 0.853 | 0.797 |
| ROC-AUC | 0.961 | 0.931 |
| PR-AUC | 0.776 | 0.688 |

---

### Stage 8 — Attention analysis

📁 `08_attention_analysis/`

**`modal_attention_extract.py`** (GPU)

Wraps the cross-attention block in a variant that returns its head-averaged
weights, streams over every test segment, and records:

- running class-averaged 10×10 attention maps (video→audio and audio→video, for
  genuine and manipulated segments);
- per-segment scalar descriptors — diagonal strength, row entropy and
  off-diagonal mass in both directions, plus segment accuracy and fake-frame
  count;
- a small set of exemplar segments with their frames, kept by extreme
  video→audio entropy — the highest-entropy genuine segments among those
  classified with 100% frame accuracy, and the lowest-entropy manipulated
  segments among those classified with at least 70% frame accuracy.

A segment counts as manipulated if it contains at least one manipulated frame.

- **Out:** `attention_data.npz` (included here — 658 genuine and 242 manipulated
  segments).

**`visualize_attention.py`** (local)

Consumes the `.npz` and produces every attention figure and statistic in the
paper: the class-averaged heatmaps, the violin/box distributions annotated with
Mann–Whitney *U* p-values and Cohen's *d*, the single-descriptor ROC curves and
the exemplar panels, plus two tables — `per_segment_metrics.csv` (one row per
test segment) and `summary_statistics.csv` (per-descriptor means, standard
deviations, p-values, effect sizes and AUCs).

```bash
modal run 08_attention_analysis/modal_attention_extract.py
modal volume get deepfake-checkpoints /attention_data.npz ./attention_data.npz

python 08_attention_analysis/visualize_attention.py \
    --data 08_attention_analysis/attention_data.npz \
    --out  attention_visualizations
```

---

## Trained weights

📁 `09_model_weights/`

| File | Model | Loader |
|---|---|---|
| `best_model.pth` | Full model | `Model_with_one_to_many_cross_attn` |
| `best_model_notransformer.pth` | Ablation | `Model_with_no_temporal_transformer` |

Both are best-validation-loss checkpoints saved by early stopping. Place them on
the `deepfake-checkpoints` volume under these exact names — the evaluation and
attention scripts look them up by default.

---

## Execution environment

| | |
|---|---|
| Training / evaluation / attention extraction | 1× NVIDIA A10G (24 GB) |
| Preprocessing (Stage 5) | CPU container, 8 cores |
| Stages 0–4 | Local CPU |
| Python | 3.11, Debian-slim container image |
| Key libraries | PyTorch, torchvision, torchaudio, webdataset, scikit-learn, MTCNN, MoviePy, OpenCV |
| Experiment tracking | Weights & Biases |

Library versions were not pinned at run time; the dependency sets are declared
in each Modal script's image definition.

---

## Reproducibility notes

- **Random seeds were not fixed.** Weight initialisation, dropout and the
  training-loader shuffle are unseeded, and mixed-precision CUDA kernels
  introduce further non-determinism. Re-running training will produce numbers
  close to, but not identical to, those reported. Evaluating the released
  checkpoints reproduces the reported metrics; note that inference also runs
  under mixed precision, so a different GPU may shift a small number of
  borderline frames.
- **Each configuration was trained once** under a fixed compute budget. Reported
  values are single-run results, not averages over seeds.
- **No hyper-parameter search was performed.** The values in Stage 6 follow
  standard practice for the components used.
- **No data augmentation** is applied anywhere in the pipeline.
- The per-frame predicted probabilities and ground-truth labels behind the
  Stage 7 metrics will be released alongside this code upon publication.

---

## Citation

Please cite the LAV-DF dataset:

```bibtex
@inproceedings{cai2022you,
  title     = {Do You Really Mean That? Content Driven Audio-Visual Deepfake
               Dataset and Multimodal Method for Temporal Forgery Localization},
  author    = {Cai, Zhixi and Stefanov, Kalin and Dhall, Abhinav and Hayat, Munawar},
  booktitle = {2022 International Conference on Digital Image Computing:
               Techniques and Applications (DICTA)},
  year      = {2022},
  pages     = {1--10},
  doi       = {10.1109/DICTA56598.2022.10034605}
}
```

---

## License

MIT — see [LICENSE](LICENSE). Free to use for reproducibility and for research
purposes generally. The underlying LAV-DF data remains subject to its own
license.
