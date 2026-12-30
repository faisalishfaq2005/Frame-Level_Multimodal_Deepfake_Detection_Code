# Audio-exchange experiments

These scripts test what the cross-attention responds to. The video frames are kept and the
audio is replaced by genuine audio from another moment or another video (mismatch), or by
audio from a segment of the opposite class in the same video.

The GPU parts run on Modal and need the `deepfake-shards` and `deepfake-checkpoints`
volumes. The analyses run locally from the files in `results/`, so **all analyses except
the two marked "shards" can be repeated without a GPU or the dataset**.

Run everything from this folder. On Windows, first `set PYTHONUTF8=1` (cmd) or
`$env:PYTHONUTF8 = "1"` (PowerShell). Requirements: `numpy pandas scipy scikit-learn`, plus
`modal` for the GPU parts.

## 1. GPU parts (inference only)

```bash
modal run modal_inference_experiments.py
modal run modal_epoch_checks.py
modal run modal_epoch_checks.py --models respe
```

Each command downloads its output to `results/` and runs the matching analysis. The first
needs three released checkpoints (all except `best_model_respe.pth`). The other two also
need the per-epoch checkpoints that `06_training` writes; run the `respe` command last,
because its analysis reads the output of the second one. The log compares confusion matrices
with the published ones and prints `OK` or a mismatch warning.

## 2. Local analyses

`CSV` stands for `../../01_data_preprocessing_stage1_split_selection/final_test.csv`, and
`SHARDS` for a folder with the `test-*.tar` files
(`modal volume get deepfake-shards test-000000.tar`, and so on up to `test-000003.tar`).

```bash
python analyze_attention_controls.py ../attention_data.npz CSV > results/attention_controls.txt
python analyze_inference.py results/v2_inference_outputs.npz CSV
python analyze_audio_reliance.py results/v2_inference_outputs.npz CSV > results/audio_reliance.txt
python modality_contribution.py results/v2_inference_outputs.npz CSV > results/modality_contribution.txt
python analyze_epochs.py results/v2_epoch_checks.npz CSV
python analyze_epochs.py results/v2_epoch_checks.npz CSV results/v2_epoch_checks_respe.npz
python compare_models.py results/v2_epoch_checks.npz results/v2_epoch_checks_respe.npz CSV > results/model_comparison.txt
python detection_table.py CSV                 # Table I of the paper -> results/detection_table.txt
python face_dependence.py                     # is attention set by the audio or the face? -> results/face_dependence.txt
python audio_probe.py SHARDS CSV > results/audio_probe.txt                                        # shards
python audio_silence.py SHARDS CSV results/v2_inference_outputs.npz > results/audio_silence.txt   # shards
```

## 3. What each result file shows

| File in `results/` | Content |
|---|---|
| `attention_controls.txt` | Entropy gap with confidence interval, within-video test, by manipulation type and segment position (CA) |
| `inference_results.txt`, `.json` | Detection and localization of three models, score/entropy fusion, untrained-model control, per-head attention |
| `epoch_checks.txt`, `.json` | CA and same-timestamp fusion at every epoch: detection, matched audio exchange, contribution of audio and face |
| `epoch_checks_with_respe.txt`, `.json` | The same with CA-Res added |
| `model_comparison.txt` | Paired confidence intervals between CA, CA-Res and same-timestamp fusion |
| `audio_reliance.txt` | Detection by manipulation type, and whose labels the predictions follow after an exchange |
| `audio_probe.txt` | Linear probe on the spectrograms alone |
| `audio_silence.txt`, `audio_cue_stats.npz` | Digital silence at edited moments |
| `modality_contribution.txt` | First version of the audio/face contribution, with one random partner per segment |
| `v2_*.npz` | Raw outputs of the GPU parts |

`epoch_checks*.txt` use every matching segment of the same video as exchange partner. They
replace the random-partner numbers in `inference_results.txt` [6]-[7] and
`modality_contribution.txt`, which are kept for completeness.

## 4. Main numbers

Change in video-to-audio attention entropy, mean [95% interval, video bootstrap]:

| Audio given to a genuine segment | CA | CA-Res |
|---|---|---|
| Genuine, wrong moment of the same video | +0.003 [-0.001, +0.007] | -0.003 [-0.005, +0.000] |
| Genuine, another video | -0.003 [-0.024, +0.020] | -0.005 [-0.039, +0.029] |
| From the edited moment, face-only videos | -0.358 [-0.426, -0.297] | -0.619 [-0.719, -0.517] |

Model tags in the files: `main`/`full` = CA, `respe` = CA-Res, `onetoone`/`one` =
same-timestamp fusion, `notransformer` = no temporal transformer.

CA has no positional encoding, so shuffling audio inside a segment only reorders its
attention columns and cannot change its entropy. CA-Res has a weak diagonal (0.160 against
0.10 by chance) that stays when the audio is swapped, so it reflects position, not matching.
