"""
Modal Training Script — Deepfake Detection  (ABLATION: No Temporal Transformer)
===============================================================================

Comparison variant of `modal_train_script.py`.

Difference from the original: the temporal transformer (sinusoidal positional
encoding + 2-layer self-attention over the 10 frames) is removed. The fused
per-frame features coming out of the bidirectional cross-attention block are
classified INDEPENDENTLY per frame by a plain linear head — there is no temporal
mixing between frames. Everything else (feature extractors, one-to-many
cross-attention fusion, loss, optimizer, schedule) is identical, so this
isolates the contribution of temporal modelling.

The classification head (`FrameClassifier`) keeps the same final Linear(768, 1)
and Dropout(0.3) that lived inside the temporal transformer, so the only thing
removed is the positional encoding + TransformerEncoder.

All checkpoints and the WandB run are tagged `notransformer` so they never
collide with the original run's artifacts on the shared `deepfake-checkpoints`
volume.

Start training (detached — safe to close laptop):
  modal run --detach modal_train_notransformer.py

Download weights when done:
  modal volume get deepfake-checkpoints /best_model_notransformer.pth  ./best_model_notransformer.pth
"""

import modal

RUN_TAG = "notransformer"

app = modal.App(f"localized-deepfake-detection-training-{RUN_TAG}")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "torchvision",
        "webdataset",
        "wandb",
        "Pillow",
        "numpy",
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
    secrets=[modal.Secret.from_name("wandb-secret")],
    timeout=43200,
)
def train_model():

    # ── Imports ───────────────────────────────────────────────────────────
    import os
    import json
    import glob
    import torch
    import torch.nn as nn
    import torchvision
    import torchvision.transforms as tv_transforms
    from torch.utils.data import default_collate
    from torch.amp import GradScaler, autocast
    import webdataset as wds
    import wandb

    # ── Model ─────────────────────────────────────────────────────────────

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


    # ── Classification head: per-frame linear (NO temporal transformer) ────
    # Replaces TemporalTransformer. Keeps the same final Linear(768,1) +
    # Dropout(0.3), but drops positional encoding and self-attention across
    # frames, so each frame is classified independently from its fused feature.
    class FrameClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.final_classification = nn.Linear(768, 1)
            self.dropout              = nn.Dropout(0.3)

        def forward(self, F):
            H = self.dropout(F)
            logits = self.final_classification(H).squeeze(-1)   # [B, N]
            return logits


    class Model_with_no_temporal_transformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.vedio_feature_extractor = VisualFeatureExtractor()
            self.audio_feature_extractor = AudioFeatureExtractor()
            self.cross_attn              = CrossModelAttention_with_OneToMany()
            self.frame_classifier        = FrameClassifier()

        def forward(self, V, A):
            B, N, C, H, W = V.shape
            V_feat = self.vedio_feature_extractor(V.view(B * N, C, H, W)).view(B, N, -1)
            B, N, C, Fq, Tq = A.shape
            A_feat = self.audio_feature_extractor(A.view(B * N, C, Fq, Tq)).view(B, N, -1)
            F_fused = self.cross_attn(V_feat, A_feat)
            return self.frame_classifier(F_fused)

    # ── Image transform (mel is already precomputed in the shards) ─────────

    image_mean = [0.5516350130830051, 0.3650281895613329, 0.32809182228818917]
    image_std  = [0.17502824654238852, 0.13733591690604727, 0.1329755471196163]

    image_transform = tv_transforms.Compose([
        tv_transforms.ToTensor(),
        tv_transforms.Normalize(mean=image_mean, std=image_std),
    ])

    # ── Early Stopping ────────────────────────────────────────────────────

    class EarlyStopping:
        def __init__(self, patience=3, min_delta=1e-4,
                     checkpoint_path=f"{CHECKPOINT_DIR}/best_model_{RUN_TAG}.pth"):
            self.patience             = patience
            self.min_delta            = min_delta
            self.checkpoint_path      = checkpoint_path
            self.best_validation_loss = float('inf')
            self.counter              = 0
            self.early_stop           = False

        def __call__(self, val_loss, model):
            if val_loss < self.best_validation_loss - self.min_delta:
                self.best_validation_loss = val_loss
                self.counter             = 0
                torch.save(model.state_dict(), self.checkpoint_path)
                print(f"New best val loss: {val_loss:.6f} — saved to {self.checkpoint_path}")
            else:
                self.counter += 1
                print(f"No improvement (current: {val_loss:.6f}, best: {self.best_validation_loss:.6f}), "
                      f"counter: {self.counter}/{self.patience}")
                if self.counter > self.patience:
                    self.early_stop = True
                    print("Early stopping triggered!")

    # ── Setup ─────────────────────────────────────────────────────────────

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")

    model     = Model_with_no_temporal_transformer().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    scaler    = GradScaler("cuda")

    # ── Data (WebDataset shards) ──────────────────────────────────────────

    with open(f"{SHARD_DIR}/counts.json") as f:
        counts = json.load(f)

    def decode_segment(sample):
        frames = torch.stack([
            image_transform(sample[f"frame{i:02d}.jpg"].convert("RGB"))
            for i in range(10)
        ])                                                       # [10, 3, 224, 224]
        audio  = torch.from_numpy(sample["audio.npy"].copy()).float()   # [10, 1, 128, 64]
        labels = torch.from_numpy(sample["labels.npy"].copy()).long()   # [10]
        return {"frames": frames, "audio": audio, "labels": labels}

    def make_loader(split, batch_size=32, shuffle=False, num_workers=4):
        urls   = sorted(glob.glob(f"{SHARD_DIR}/{split}-*.tar"))
        stages = [wds.SimpleShardList(urls)]
        if shuffle:
            stages.append(wds.shuffle(len(urls)))
        stages += [
            wds.split_by_worker,
            wds.tarfile_to_samples(),
        ]
        if shuffle:
            stages.append(wds.shuffle(1000))
        stages += [
            wds.decode("pil"),
            wds.map(decode_segment),
            wds.batched(batch_size, collation_fn=default_collate, partial=not shuffle),
        ]
        dataset = wds.DataPipeline(*stages)
        return wds.WebLoader(dataset, batch_size=None, num_workers=num_workers, pin_memory=True)

    train_loader = make_loader("train", 32, shuffle=True,  num_workers=8)
    val_loader   = make_loader("val",   32, shuffle=False, num_workers=0)
    test_loader  = make_loader("test",  32, shuffle=False, num_workers=0)
    print(f"Train: {counts.get('train')} | Val: {counts.get('val')} | Test: {counts.get('test')} segments")

    # ── WandB ─────────────────────────────────────────────────────────────

    wandb.login(key=os.environ["WANDB_API_KEY"])
    wandb.init(
        project="localized_deepfake_detection_ablations",
        name=f"run-modal-a10g-{RUN_TAG}",
        config={
            "epochs": 7, "batch_size": 32, "learning_rate": 1e-4,
            "optimizer": "AdamW", "scheduler": "ReduceLROnPlateau",
            "architecture": "Model_with_no_temporal_transformer",
            "ablation": "no temporal transformer (per-frame linear head)",
            "mixed_precision": True, "gpu": "A10G",
        },
    )

    # ── Train / Eval step ─────────────────────────────────────────────────

    def run_epoch(model, train_loader, val_loader, criterion, optimizer, scaler, device, early_stopping, scheduler):
        # ---- train ----
        model.train()
        total_train_loss = 0.0
        n_train_batches  = 0
        size             = counts.get("train", 0)

        for i, batch in enumerate(train_loader):
            V      = batch['frames'].to(device)
            A      = batch['audio'].to(device)
            labels = batch['labels'].float().to(device)

            optimizer.zero_grad()
            with autocast("cuda"):
                pred = model(V, A)
                loss = criterion(pred, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_train_loss += loss.item()
            n_train_batches  += 1
            if i % 16 == 0:
                print(f"  loss: {loss.item():>7f}  [{(i+1)*len(V):>5d}/{size:>5d}]")

        avg_train_loss = total_train_loss / max(1, n_train_batches)
        print(f"  Training Loss: {avg_train_loss:.6f}")

        # ---- validate ----
        model.eval()
        total_val_loss, correct, total, n_val_batches = 0.0, 0, 0, 0

        with torch.no_grad():
            for j, batch in enumerate(val_loader):
                if j % 5 == 0:
                    print(f"  val batch {j}", flush=True)
                V      = batch['frames'].to(device)
                A      = batch['audio'].to(device)
                labels = batch['labels'].float().to(device)
                with autocast("cuda"):
                    pred = model(V, A)
                    loss = criterion(pred, labels)
                total_val_loss += loss.item()
                n_val_batches  += 1
                predicted = (torch.sigmoid(pred) > 0.5).long()
                correct   += (predicted == labels.long()).sum().item()
                total     += labels.numel()

        avg_val_loss = total_val_loss / max(1, n_val_batches)
        val_acc      = correct / max(1, total)
        print(f"  Val Loss: {avg_val_loss:.6f} | Val Accuracy: {val_acc:.4f}")

        wandb.log({
            "train_loss": avg_train_loss, "val_loss": avg_val_loss,
            "val_accuracy": val_acc, "learning_rate": optimizer.param_groups[0]["lr"],
        })

        scheduler.step(avg_val_loss)
        early_stopping(avg_val_loss, model)
        return avg_train_loss, avg_val_loss, val_acc, early_stopping.early_stop

    # ── Training Loop ─────────────────────────────────────────────────────

    epochs         = 7
    train_losses   = []
    val_losses     = []
    val_accuracies = []
    early_stopping = EarlyStopping()

    for i in range(epochs):
        print(f"\nEpoch {i + 1}/{epochs}")
        avg_train_loss, avg_val_loss, val_acc, stop = run_epoch(
            model, train_loader, val_loader, criterion,
            optimizer, scaler, device, early_stopping, scheduler,
        )
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        val_accuracies.append(val_acc)

        epoch_ckpt = f"{CHECKPOINT_DIR}/epoch_{i + 1}_{RUN_TAG}.pth"
        torch.save(model.state_dict(), epoch_ckpt)
        checkpoint_volume.commit()
        print(f"  Checkpoint saved: {epoch_ckpt}")

        if stop:
            break

    torch.save(model.state_dict(), f"{CHECKPOINT_DIR}/final_model_{RUN_TAG}.pth")
    checkpoint_volume.commit()
    print(f"\nFinal model saved to /checkpoints/final_model_{RUN_TAG}.pth")
    wandb.finish()


# ── Local entry point ──────────────────────────────────────────────────────

@app.local_entrypoint()
def main():
    train_model.remote()
