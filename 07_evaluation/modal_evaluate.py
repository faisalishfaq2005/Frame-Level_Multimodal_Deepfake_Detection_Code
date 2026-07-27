"""
Modal Evaluation Script — Deepfake Detection
============================================

Standalone GPU job that loads the trained model from the `deepfake-checkpoints`
volume, runs it over the TEST shards in the `deepfake-shards` volume, and reports
full classification metrics.

Metrics are computed at the FRAME level (each of the 10 frames per segment is an
independent real/fake decision), which is exactly how the model was trained and
validated: the model emits per-frame logits [B, 10] and training thresholds
sigmoid(logit) > 0.5.

Reported:
  accuracy, precision, recall, F1 (positive class = 1 = fake, plus macro),
  specificity, ROC-AUC, PR-AUC (average precision), confusion matrix,
  full sklearn classification report, and support counts.

Run:
  modal run modal_evaluate.py                              # best_model.pth on test split
  modal run modal_evaluate.py --split val                  # sanity-check on val split
  modal run modal_evaluate.py --checkpoint final_model.pth # a different checkpoint
  modal run modal_evaluate.py --threshold 0.5

Results are also written to  /checkpoints/eval_<split>_<checkpoint>.json  on the
checkpoint volume for later download:
  modal volume get deepfake-checkpoints /eval_test_best_model.json ./eval.json
"""

import modal

app = modal.App("localized-deepfake-detection-evaluation")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "torchvision",
        "webdataset",
        "Pillow",
        "numpy",
        "scikit-learn",
    )
)

shards_volume     = modal.Volume.from_name("deepfake-shards")
checkpoint_volume = modal.Volume.from_name("deepfake-checkpoints", create_if_missing=True)

SHARD_DIR      = "/shards"
CHECKPOINT_DIR = "/checkpoints"


@app.function(
    image=image,
    gpu="A10G",
    volumes={
        SHARD_DIR:      shards_volume,
        CHECKPOINT_DIR: checkpoint_volume,
    },
    timeout=3600,
)
def evaluate(split: str = "test", checkpoint: str = "best_model.pth", threshold: float = 0.5):

    # ── Imports ───────────────────────────────────────────────────────────
    import os
    import json
    import glob
    import math
    import numpy as np
    import torch
    import torch.nn as nn
    import torchvision
    import torchvision.transforms as tv_transforms
    from torch.utils.data import default_collate
    from torch.amp import autocast
    import webdataset as wds
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        confusion_matrix, roc_auc_score, average_precision_score,
        classification_report,
    )

    # ── Model (identical to modal_train_script.py) ────────────────────────

    class VisualFeatureExtractor(nn.Module):
        def __init__(self):
            super().__init__()
            self.efficientnet_b1 = torchvision.models.efficientnet_b1(
                weights=torchvision.models.EfficientNet_B1_Weights.IMAGENET1K_V2
            ).features
            self.avgpool  = nn.AdaptiveAvgPool2d((1, 1))
            self.linear   = nn.Linear(1280, 768)
            self.dropout  = nn.Dropout(0.1)

        def forward(self, x):
            outputs = self.efficientnet_b1(x)
            outputs = self.avgpool(outputs)
            outputs = outputs.flatten(1)
            outputs = self.linear(outputs)
            outputs = self.dropout(outputs)
            return outputs


    class AudioFeatureExtractor(nn.Module):
        def __init__(self):
            super().__init__()
            self.feature_extractor = nn.Sequential(
                nn.Conv2d(1,  32, 3, padding=1), nn.BatchNorm2d(32),  nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),  nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.fc      = nn.Linear(128, 768)
            self.dropout = nn.Dropout(0.2)

        def forward(self, x):
            outputs = self.feature_extractor(x)
            outputs = outputs.view(outputs.size(0), -1)
            outputs = self.fc(outputs)
            outputs = self.dropout(outputs)
            return outputs


    class CrossModelAttention_with_OneToMany(nn.Module):
        def __init__(self, in_dim=768):
            super().__init__()
            self.Multi_Head_attention_Vedio_to_Audio = nn.MultiheadAttention(768, num_heads=4, batch_first=True, dropout=0.1)
            self.Multi_Head_attention_Audio_to_Vedio = nn.MultiheadAttention(768, num_heads=4, batch_first=True, dropout=0.1)
            self.video_norm   = nn.LayerNorm(768)
            self.audio_norm   = nn.LayerNorm(768)
            self.linear_proj  = nn.Linear(in_dim * 2, in_dim)
            self.dropout      = nn.Dropout(0.2)

        def forward(self, vedio_features, audio_features):
            vedio_features = self.video_norm(vedio_features)
            audio_features = self.audio_norm(audio_features)
            V_attn, _ = self.Multi_Head_attention_Vedio_to_Audio(query=vedio_features, key=audio_features, value=audio_features)
            A_attn, _ = self.Multi_Head_attention_Audio_to_Vedio(query=audio_features, key=vedio_features, value=vedio_features)
            F_cat = torch.cat([V_attn, A_attn], dim=-1)
            F_cat = self.linear_proj(F_cat)
            F_cat = self.dropout(F_cat)
            return F_cat


    class positional_embeddings:
        @staticmethod
        def get_sinusoidal_positional_encoding(max_len, embed_dim):
            position = torch.arange(0, max_len).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, embed_dim, 2) * -(math.log(10000.0) / embed_dim))
            pe = torch.zeros(max_len, embed_dim)
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            return pe


    class TemporalTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            pe = positional_embeddings.get_sinusoidal_positional_encoding(200, 768).unsqueeze(0)
            self.register_buffer("positional_embeddings", pe)
            encoder_layer = nn.TransformerEncoderLayer(d_model=768, nhead=4, dim_feedforward=768 * 4, dropout=0.2, batch_first=True)
            self.TransformerEncoder     = nn.TransformerEncoder(encoder_layer, num_layers=2)
            self.final_classification   = nn.Linear(768, 1)
            self.dropout                = nn.Dropout(0.3)

        def forward(self, F):
            N = F.size(1)
            F = F + self.positional_embeddings[:, :N, :]
            H = self.TransformerEncoder(F)
            H = self.dropout(H)
            logits = self.final_classification(H).squeeze(-1)
            return logits


    class Model_with_one_to_many_cross_attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.vedio_feature_extractor = VisualFeatureExtractor()
            self.audio_feature_extractor = AudioFeatureExtractor()
            self.cross_attn              = CrossModelAttention_with_OneToMany()
            self.temporal_transformer    = TemporalTransformer()

        def forward(self, V, A):
            B, N, C, H, W = V.shape
            V_feat = self.vedio_feature_extractor(V.view(B * N, C, H, W)).view(B, N, -1)
            B, N, C, Fq, Tq = A.shape
            A_feat = self.audio_feature_extractor(A.view(B * N, C, Fq, Tq)).view(B, N, -1)
            F_fused = self.cross_attn(V_feat, A_feat)
            return self.temporal_transformer(F_fused)

    # ── Data (identical decode path to training) ──────────────────────────

    image_mean = [0.5516350130830051, 0.3650281895613329, 0.32809182228818917]
    image_std  = [0.17502824654238852, 0.13733591690604727, 0.1329755471196163]
    image_transform = tv_transforms.Compose([
        tv_transforms.ToTensor(),
        tv_transforms.Normalize(mean=image_mean, std=image_std),
    ])

    def decode_segment(sample):
        frames = torch.stack([
            image_transform(sample[f"frame{i:02d}.jpg"].convert("RGB"))
            for i in range(10)
        ])
        audio  = torch.from_numpy(sample["audio.npy"].copy()).float()
        labels = torch.from_numpy(sample["labels.npy"].copy()).long()
        return {"frames": frames, "audio": audio, "labels": labels}

    def make_loader(split, batch_size=32):
        urls = sorted(glob.glob(f"{SHARD_DIR}/{split}-*.tar"))
        dataset = wds.DataPipeline(
            wds.SimpleShardList(urls),
            wds.split_by_worker,
            wds.tarfile_to_samples(),
            wds.decode("pil"),
            wds.map(decode_segment),
            wds.batched(batch_size, collation_fn=default_collate, partial=True),
        )
        return urls, wds.WebLoader(dataset, batch_size=None, num_workers=0, pin_memory=True)

    # ── Setup ─────────────────────────────────────────────────────────────

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")

    counts_path = f"{SHARD_DIR}/counts.json"
    counts = {}
    if os.path.exists(counts_path):
        with open(counts_path) as f:
            counts = json.load(f)
    print(f"Segment counts: {counts}")

    ckpt_path = f"{CHECKPOINT_DIR}/{checkpoint}"
    if not os.path.exists(ckpt_path):
        print(f"ERROR: checkpoint not found: {ckpt_path}")
        print("available:", [f for f in os.listdir(CHECKPOINT_DIR) if f.endswith(".pth")])
        return
    print(f"Loading checkpoint: {ckpt_path}")

    model = Model_with_one_to_many_cross_attn().to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    urls, loader = make_loader(split, batch_size=32)
    if not urls:
        print(f"ERROR: no shards found for split '{split}' in {SHARD_DIR}")
        print("available:", sorted(os.listdir(SHARD_DIR)))
        return
    print(f"Evaluating split '{split}' over {len(urls)} shard(s), threshold={threshold}\n")

    # ── Inference ─────────────────────────────────────────────────────────

    all_scores = []   # sigmoid probabilities, per frame
    all_labels = []   # ground truth 0/1, per frame
    n_segments = 0

    with torch.no_grad():
        for b, batch in enumerate(loader):
            V      = batch['frames'].to(device)
            A      = batch['audio'].to(device)
            labels = batch['labels'].to(device)          # [B, 10]
            with autocast("cuda"):
                logits = model(V, A)                      # [B, 10]
            scores = torch.sigmoid(logits.float())

            all_scores.append(scores.flatten().cpu().numpy())
            all_labels.append(labels.flatten().cpu().numpy())
            n_segments += V.size(0)
            if b % 5 == 0:
                print(f"  batch {b}  (segments so far: {n_segments})", flush=True)

    y_score = np.concatenate(all_scores)
    y_true  = np.concatenate(all_labels).astype(int)
    y_pred  = (y_score > threshold).astype(int)

    n_frames = int(y_true.shape[0])
    print(f"\nDone. {n_segments} segments  →  {n_frames} frame-level predictions.")

    # ── Metrics ───────────────────────────────────────────────────────────

    acc          = accuracy_score(y_true, y_pred)
    prec         = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec          = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1           = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1_macro     = f1_score(y_true, y_pred, average="macro", zero_division=0)
    prec_macro   = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec_macro    = recall_score(y_true, y_pred, average="macro", zero_division=0)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    # AUC metrics need both classes present
    try:
        roc_auc = roc_auc_score(y_true, y_score)
    except ValueError:
        roc_auc = float("nan")
    try:
        pr_auc = average_precision_score(y_true, y_score)
    except ValueError:
        pr_auc = float("nan")

    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())

    # ── Report ────────────────────────────────────────────────────────────

    print("\n" + "=" * 60)
    print(f"  EVALUATION REPORT — split='{split}'  checkpoint='{checkpoint}'")
    print("=" * 60)
    print(f"  Frames evaluated : {n_frames}  (real/0: {n_neg}, fake/1: {n_pos})")
    print(f"  Threshold        : {threshold}")
    print("-" * 60)
    print(f"  Accuracy         : {acc:.4f}")
    print(f"  Precision (fake) : {prec:.4f}")
    print(f"  Recall    (fake) : {rec:.4f}")
    print(f"  F1        (fake) : {f1:.4f}")
    print(f"  Specificity      : {specificity:.4f}")
    print(f"  Precision (macro): {prec_macro:.4f}")
    print(f"  Recall    (macro): {rec_macro:.4f}")
    print(f"  F1        (macro): {f1_macro:.4f}")
    print(f"  ROC-AUC          : {roc_auc:.4f}")
    print(f"  PR-AUC (AvgPrec) : {pr_auc:.4f}")
    print("-" * 60)
    print("  Confusion matrix (rows=true, cols=pred):")
    print(f"                 pred_real   pred_fake")
    print(f"     true_real   {tn:>9d}   {fp:>9d}")
    print(f"     true_fake   {fn:>9d}   {tp:>9d}")
    print("-" * 60)
    print("  sklearn classification_report:")
    print(classification_report(
        y_true, y_pred, labels=[0, 1],
        target_names=["real(0)", "fake(1)"], zero_division=0,
    ))
    print("=" * 60)

    # ── Persist results ───────────────────────────────────────────────────

    results = {
        "split": split,
        "checkpoint": checkpoint,
        "threshold": threshold,
        "n_segments": n_segments,
        "n_frames": n_frames,
        "n_real": n_neg,
        "n_fake": n_pos,
        "accuracy": acc,
        "precision_fake": prec,
        "recall_fake": rec,
        "f1_fake": f1,
        "specificity": specificity,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "f1_macro": f1_macro,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
    ckpt_stem = os.path.splitext(checkpoint)[0]
    out_path  = f"{CHECKPOINT_DIR}/eval_{split}_{ckpt_stem}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    checkpoint_volume.commit()
    print(f"\nSaved metrics to {out_path}")


@app.local_entrypoint()
def main(split: str = "test", checkpoint: str = "best_model.pth", threshold: float = 0.5):
    evaluate.remote(split=split, checkpoint=checkpoint, threshold=threshold)
