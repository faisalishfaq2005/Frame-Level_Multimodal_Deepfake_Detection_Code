# Attention Without Alignment: What Cross-Modal Attention Learns in Audio-Visual Deepfake Localization

Code, trained weights and result files accompanying the paper (working title).

Audio-visual deepfake detectors often use cross-attention in the hope that it checks
whether voice and face match. This repository trains frame-level detectors that differ
only in one component, and then tests what the attention has learned by exchanging the
audio while keeping the video frames.

Each model takes a segment of 10 consecutive sampled frames and their 10 aligned audio
windows, and emits one real/fake decision **per frame**, so manipulated spans can be
localised in time.

| Model | Fusion of audio and video | Tag |
|---|---|---|
| Cross-attention (CA) | attended features only | *(none)*, `full`, `main` |
| Residual cross-attention (CA-Res) | own features + attended features, with positional encoding | `respe` |
| Same-timestamp fusion | features of the same frame concatenated, no attention | `onetoone`, `one` |
| No temporal transformer | as CA, but each frame classified independently | `notransformer` |

**Main findings** (150 LAV-DF test videos; one training run per model)

1. In both cross-attention designs, replacing genuine audio with mismatched genuine audio
   changes neither the video→audio attention entropy nor the predictions measurably.
2. The attention does react to audio from the edited moment, even in videos where only the
   face was manipulated.
3. Same-timestamp fusion detects better than CA. CA-Res closes that gap, but shows no
   measurable gain over same-timestamp fusion (AP +0.004, 95% CI [−0.018, +0.029]).

Everything here is organised as a pipeline. Each numbered folder is one stage,
and the stages must be run in order — each one consumes the output of the
previous one.

---

## Contents

```
Frame-Level_Multimodal_Deepfake_Detection_Code/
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
├── 06_training/                                          Four models
│   ├── modal_train_script.py                             CA
│   ├── modal_train_notransformer.py                      no temporal transformer
│   ├── modal_train_onetoone.py                           same-timestamp fusion
│   ├── modal_train_residual_pe.py                        CA-Res
│   └── training_history_respe.json
│
├── 07_evaluation/                                        Frame-level metrics
│   ├── modal_evaluate.py
│   ├── modal_evaluate_notransformer.py
│   ├── modal_evaluate_onetoone.py
│   ├── modal_evaluate_residual_pe.py
│   └── evaluation_results.txt
│
├── 08_attention_analysis/                                What the attention learned
│   ├── modal_attention_extract.py
│   ├── visualize_attention.py
│   ├── attention_data.npz
│   └── audio_exchange/                                   Audio-exchange experiments
│       ├── README.md
│       ├── modal_*.py, *.py
│       └── results/
│
├── 09_model_weights/                                     Trained checkpoints
│   ├── best_model.pth
│   ├── best_model_notransformer.pth
│   ├── best_model_onetoone.pth
│   └── best_model_respe.pth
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

On Windows, set `PYTHONUTF8=1` before running Modal commands (`set PYTHONUTF8=1` in cmd,
`$env:PYTHONUTF8 = "1"` in PowerShell).

The weights are stored with [Git LFS](https://git-lfs.com): run `git lfs install` before
cloning, or `git lfs pull` afterwards.

`visualize_attention.py` and the analysis scripts in `08_attention_analysis/audio_exchange/`
run locally:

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
>
> Manipulation types (both / audio only / face only): train 699 / 668 / 633, validation
> 25 / 23 / 27, test 57 / 52 / 41.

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
- Label each timestamp with `find_fake_periods()`, which marks a frame `1`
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

> **Known issue.** The fallback for a video that cannot be read refers to an undefined
> variable, so such a video stops the script with a `NameError`; it is not silently
> replaced. All videos used in the paper are present (12,000 / 450 / 900 segments =
> 2,000 / 75 / 150 videos × 6).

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

Each audio window covers about 0.13 s, so typically only about 11 of the 64 spectrogram
columns contain audio and the rest is constant padding.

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

**`modal_train_script.py`** — cross-attention model, CA (A10G GPU)

Architecture:

| Component | Detail |
|---|---|
| Visual encoder | EfficientNet-B1 (`IMAGENET1K_V2`) → avgpool → Linear(1280→768), dropout 0.1 |
| Audio encoder | Conv2d(1→32)→BN→ReLU→MaxPool2d(2), Conv2d(32→64)→BN→ReLU→MaxPool2d(2), Conv2d(64→128)→BN→ReLU→AdaptiveAvgPool2d(1), then Linear(128→768), dropout 0.2 |
| Cross-attention | Two `MultiheadAttention` blocks (768-d, 4 heads, dropout 0.1): video→audio and audio→video, each preceded by LayerNorm; outputs concatenated and projected 1536→768. **No residual connection and no positional encoding** |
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

**`modal_train_onetoone.py`** — same-timestamp fusion

Replaces the cross-attention block by `W[v_t ; a_t]`: the two features of the same frame
are concatenated and projected 1536→768. The file originally used on Modal for this run
was not kept; the script joins the original model class to the training code shared by
the other variants. The released weights load into it with no missing or unexpected keys.

**`modal_train_residual_pe.py`** — residual cross-attention, CA-Res

Adds the sinusoidal positional encoding to the normalised inputs of the attention block and
a residual path around it, `W[v + Attn(v→a) ; a + Attn(a→v)]`. This adds no trainable
parameters, and without its attention terms the model is exactly same-timestamp fusion.
It uses seed 0 and logs to a JSON file instead of W&B; its loss history is in
`training_history_respe.json`. It refuses to overwrite an earlier run unless given
`--overwrite`; the other three scripts replace existing files of the same name.

| Model | Parameters | Selected epoch (lowest validation loss) |
|---|---|---|
| CA | 27.8 M | 6 |
| CA-Res | 27.8 M | 7 |
| Same-timestamp | 23.0 M | 6 |
| No temporal transformer | 13.6 M | not recorded |

```bash
modal run --detach 06_training/modal_train_script.py
modal run --detach 06_training/modal_train_notransformer.py
modal run --detach 06_training/modal_train_onetoone.py
modal run --detach 06_training/modal_train_residual_pe.py
```

---

### Stage 7 — Evaluation

📁 `07_evaluation/`

**`modal_evaluate.py`**, **`modal_evaluate_notransformer.py`**,
**`modal_evaluate_onetoone.py`** and **`modal_evaluate_residual_pe.py`**

Run the trained checkpoints over the test shards and report frame-level metrics
at threshold 0.5: accuracy, precision/recall/F1 for the manipulated class,
specificity, macro averages, ROC-AUC, PR-AUC and the confusion matrix.

```bash
modal run 07_evaluation/modal_evaluate.py
modal run 07_evaluation/modal_evaluate_notransformer.py
modal run 07_evaluation/modal_evaluate_onetoone.py
modal run 07_evaluation/modal_evaluate_residual_pe.py
```

**`evaluation_results.txt`** holds the metrics of all four models on the 9,000 test frames
(8,104 genuine / 896 manipulated):

| Metric | No temporal transformer | CA | CA-Res | Same-timestamp |
|---|---|---|---|---|
| Accuracy | 0.933 | 0.947 | 0.964 | 0.962 |
| Precision (fake) | 0.704 | 0.730 | 0.849 | 0.867 |
| Recall (fake) | 0.571 | 0.742 | 0.776 | 0.729 |
| F1 (fake) | 0.631 | 0.736 | 0.810 | 0.792 |
| Specificity | 0.973 | 0.970 | 0.985 | 0.988 |
| Macro F1 | 0.797 | 0.853 | 0.895 | 0.886 |
| ROC-AUC | 0.931 | 0.961 | 0.973 | 0.966 |
| PR-AUC (AP) | 0.688 | 0.776 | 0.874 | 0.869 |
| Localization AP@0.5 | 0.174 | 0.336 | 0.499 | 0.451 |
| Localization AP@0.75 | 0.063 | 0.141 | 0.288 | 0.237 |

The CA-Res column and both localization rows were computed from the full-precision outputs
in `08_attention_analysis/audio_exchange/results/`; the other values come from the
evaluation scripts, which use mixed precision. The two routes differ by about 0.002 at most.
The differences between CA-Res and same-timestamp fusion are within the uncertainty of the
test set (`model_comparison.txt`). With 60 sampled frames per video, a perfect frame
classifier would reach localization AP 0.984 / 0.801 at these thresholds.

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

Consumes the `.npz` and produces the descriptive figures and statistics: the class-averaged heatmaps, the violin/box distributions annotated with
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

**`audio_exchange/`** — the main experiments of the paper

The descriptors above show *that* attention is more concentrated on manipulated segments
(video→audio entropy 1.944 vs 1.600), not *why*. Lower entropy must not be read as detected
audio-visual inconsistency: mismatched genuine audio does not lower it. The scripts in this
folder test this by exchanging audio between segments, and hold the localization, epoch
stability, untrained-model and silence analyses. Commands and a map from each result file to
its finding are in [`audio_exchange/README.md`](08_attention_analysis/audio_exchange/README.md).

```bash
modal run 08_attention_analysis/audio_exchange/modal_inference_experiments.py
modal run 08_attention_analysis/audio_exchange/modal_epoch_checks.py
modal run 08_attention_analysis/audio_exchange/modal_epoch_checks.py --models respe
```

---

## Trained weights

📁 `09_model_weights/`

| File | Model | Loader |
|---|---|---|
| `best_model.pth` | CA | `Model_with_one_to_many_cross_attn` |
| `best_model_notransformer.pth` | No temporal transformer | `Model_with_no_temporal_transformer` |
| `best_model_onetoone.pth` | Same-timestamp fusion | `Model_with_one_to_one_cross_attn` |
| `best_model_respe.pth` | CA-Res | `Model_with_residual_pe_cross_attn` |

All four are best-validation-loss checkpoints saved by early stopping. Place them on
the `deepfake-checkpoints` volume under these exact names — the evaluation and
attention scripts look them up by default. The per-epoch checkpoints used by
`modal_epoch_checks.py` are not included (about 2 GB); Stage 6 writes them.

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

- **Random seeds were not fixed**, except for CA-Res (seed 0). Weight initialisation, dropout and the
  training-loader shuffle are unseeded, and mixed-precision CUDA kernels
  introduce further non-determinism. Re-running training will produce numbers
  close to, but not identical to, those reported. Evaluating the released
  checkpoints reproduces the reported metrics; note that inference also runs
  under mixed precision, so a different GPU may shift a small number of
  borderline frames.
- **Each configuration was trained once** under a fixed compute budget. Reported
  values are single-run results, not averages over seeds. The main findings were also
  checked at each of the 7 training epochs; this shows stability during training, not
  across seeds.
- **CA-Res was added after the first three models had been analysed**, to test whether the
  findings hold for a stronger attention block.
- **No hyper-parameter search was performed.** The values in Stage 6 follow
  standard practice for the components used.
- **No data augmentation** is applied anywhere in the pipeline.
- **Per-frame outputs are included.** `v2_inference_outputs.npz` (CA, no temporal
  transformer, same-timestamp) and `v2_epoch_checks_respe.npz` (CA-Res), both in
  `08_attention_analysis/audio_exchange/results/`, hold the logits and labels of all test
  frames.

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
