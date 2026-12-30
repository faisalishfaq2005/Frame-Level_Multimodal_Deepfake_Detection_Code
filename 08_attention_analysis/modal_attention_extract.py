"""
Modal Attention Extractor — Deepfake Detection
==============================================

Loads the trained model from the `deepfake-checkpoints` volume, wraps the
cross-attention block with an attention-returning variant, streams over EVERY
segment in the TEST shards, and dumps a single compressed `.npz` on the
checkpoint volume with everything needed for population-level analysis.

Rather than saving every segment (gigabytes of frames/maps), it saves:
  - averaged 10x10 attention heatmaps per class (V->A and A->V, real and fake)
  - per-segment SCALAR metrics (diagonal strength, entropy, off-diagonal) so the
    visualizer can build distributions / box plots and run significance tests
  - a few EXEMPLAR segments (with frames) with the most extreme entropy:
      real -> most spread-out V->A attention, correctly classified
      fake -> most collapsed  V->A attention, correctly classified

Heavy GPU work happens here; the tiny `.npz` is what you download and plot
locally with `visualize_attention.py`.

Run:
  modal run modal_attention_extract.py                       # all test segments
  modal run modal_attention_extract.py --min-fake-frames 3   # stricter "fake" segments
  modal run modal_attention_extract.py --n-exemplars 4       # keep 4 exemplars per class
  modal run modal_attention_extract.py --checkpoint final_model.pth

Then download the result (see the printed path at the end):
  modal volume get deepfake-checkpoints /attention_data.npz ./attention_data.npz
"""

import modal

app = modal.App("localized-deepfake-detection-attention")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "torchvision",
        "webdataset",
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
    timeout=3600,
)
def extract(
    split: str = "test",
    checkpoint: str = "best_model.pth",
    min_fake_frames: int = 1,
    n_exemplars: int = 3,
    max_batches: int = 0,
):
    import os
    import glob
    import math
    import numpy as np
    import torch
    import torch.nn as nn
    import torchvision
    import torchvision.transforms as tv_transforms
    from torch.utils.data import default_collate
    import webdataset as wds

    # ── Base model (identical to modal_train_script.py) ───────────────────

    class VisualFeatureExtractor(nn.Module):
        def __init__(self):
            super().__init__()
            self.efficientnet_b1 = torchvision.models.efficientnet_b1(weights=None).features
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
        """Original block — used only to hold the trained weights we copy over."""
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

    class CrossModelAttention_with_OneToMany_Visualize(nn.Module):
        """Same block, but returns the (head-averaged) attention weights."""
        def __init__(self, in_dim=768):
            super().__init__()
            self.Multi_Head_attention_Vedio_to_Audio = nn.MultiheadAttention(768, num_heads=4, batch_first=True, dropout=0.1)
            self.Multi_Head_attention_Audio_to_Vedio = nn.MultiheadAttention(768, num_heads=4, batch_first=True, dropout=0.1)
            self.video_norm   = nn.LayerNorm(768)
            self.audio_norm   = nn.LayerNorm(768)
            self.linear_proj  = nn.Linear(in_dim * 2, in_dim)
            self.dropout      = nn.Dropout(0.2)

        def forward(self, vedio_features, audio_features, return_attention=False):
            vedio_features = self.video_norm(vedio_features)
            audio_features = self.audio_norm(audio_features)
            V_attn, V_w = self.Multi_Head_attention_Vedio_to_Audio(
                query=vedio_features, key=audio_features, value=audio_features,
                need_weights=True, average_attn_weights=True)
            A_attn, A_w = self.Multi_Head_attention_Audio_to_Vedio(
                query=audio_features, key=vedio_features, value=vedio_features,
                need_weights=True, average_attn_weights=True)
            F_cat = torch.cat([V_attn, A_attn], dim=-1)
            F_cat = self.linear_proj(F_cat)
            F_cat = self.dropout(F_cat)
            if return_attention:
                return F_cat, V_w, A_w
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

    class Model_with_attention_visualization(nn.Module):
        def __init__(self, base_model):
            super().__init__()
            self.vedio_feature_extractor = base_model.vedio_feature_extractor
            self.audio_feature_extractor = base_model.audio_feature_extractor
            self.cross_attn = CrossModelAttention_with_OneToMany_Visualize()
            self.cross_attn.load_state_dict(base_model.cross_attn.state_dict())
            self.temporal_transformer = base_model.temporal_transformer

        def forward(self, V, A, return_attention=False):
            B, N, C, H, W = V.shape
            V_feat = self.vedio_feature_extractor(V.view(B * N, C, H, W)).view(B, N, -1)
            B, N, C, Fq, Tq = A.shape
            A_feat = self.audio_feature_extractor(A.view(B * N, C, Fq, Tq)).view(B, N, -1)
            if return_attention:
                F_fused, V_w, A_w = self.cross_attn(V_feat, A_feat, return_attention=True)
                return self.temporal_transformer(F_fused), V_w, A_w
            F_fused = self.cross_attn(V_feat, A_feat)
            return self.temporal_transformer(F_fused)

    # ── Data (identical decode path to training) ──────────────────────────

    image_mean = [0.5516350130830051, 0.3650281895613329, 0.32809182228818917]
    image_std  = [0.17502824654238852, 0.13733591690604727, 0.1329755471196163]
    image_transform = tv_transforms.Compose([
        tv_transforms.ToTensor(),
        tv_transforms.Normalize(mean=image_mean, std=image_std),
    ])
    mean_t = torch.tensor(image_mean).view(1, 3, 1, 1)
    std_t  = torch.tensor(image_std).view(1, 3, 1, 1)

    def decode_segment(sample):
        frames = torch.stack([
            image_transform(sample[f"frame{i:02d}.jpg"].convert("RGB")) for i in range(10)
        ])
        audio  = torch.from_numpy(sample["audio.npy"].copy()).float()
        labels = torch.from_numpy(sample["labels.npy"].copy()).long()
        return {"__key__": sample["__key__"], "frames": frames, "audio": audio, "labels": labels}

    def collate(samples):
        keys = [s["__key__"] for s in samples]
        batch = default_collate([{k: s[k] for k in ("frames", "audio", "labels")} for s in samples])
        batch["__key__"] = keys
        return batch

    urls = sorted(glob.glob(f"{SHARD_DIR}/{split}-*.tar"))
    if not urls:
        print(f"ERROR: no shards for split '{split}' in {SHARD_DIR}; have:", sorted(os.listdir(SHARD_DIR)))
        return
    dataset = wds.DataPipeline(
        wds.SimpleShardList(urls),
        wds.split_by_worker,
        wds.tarfile_to_samples(),
        wds.decode("pil"),
        wds.map(decode_segment),
        wds.batched(32, collation_fn=collate, partial=True),
    )
    loader = wds.WebLoader(dataset, batch_size=None, num_workers=0, pin_memory=True)

    # ── Load model ────────────────────────────────────────────────────────

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    ckpt_path = f"{CHECKPOINT_DIR}/{checkpoint}"
    if not os.path.exists(ckpt_path):
        print(f"ERROR: checkpoint not found: {ckpt_path}; have:",
              [f for f in os.listdir(CHECKPOINT_DIR) if f.endswith(".pth")])
        return
    print(f"Loading {ckpt_path}")
    base = Model_with_one_to_many_cross_attn()
    base.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model = Model_with_attention_visualization(base).to(device)
    model.eval()

    # ── Stream over ALL segments ──────────────────────────────────────────
    #
    # We do NOT store every segment's frames/maps (that would be gigabytes).
    # Instead we:
    #   (a) accumulate the running SUM of the 10x10 maps per class  -> averaged heatmaps
    #   (b) record scalar metrics per segment (tiny)                -> distributions / stats
    #   (c) keep a few EXEMPLAR segments (with frames) with the most extreme entropy:
    #         real  -> most spread-out V->A attention (highest entropy), correctly classified
    #         fake  -> most collapsed V->A attention  (lowest entropy),  correctly classified

    def denorm_to_uint8(frames_cpu):
        x = frames_cpu * std_t + mean_t
        x = x.clamp(0, 1).mul(255).byte()
        return x.permute(0, 2, 3, 1).numpy()

    def seg_metrics(v2a, a2v, preds, labs):
        N = v2a.shape[0]
        return {
            "v2a_diag": float(np.mean(np.diag(v2a))),
            "a2v_diag": float(np.mean(np.diag(a2v))),
            "v2a_ent":  float((-np.sum(v2a * np.log(v2a + 1e-10), axis=1)).mean()),
            "a2v_ent":  float((-np.sum(a2v * np.log(a2v + 1e-10), axis=1)).mean()),
            "v2a_off":  float((v2a.sum() - np.trace(v2a)) / N),
            "a2v_off":  float((a2v.sum() - np.trace(a2v)) / N),
            "acc":      float((preds == labs).mean() * 100.0),
        }

    # (a) running sums for averaged heatmaps
    sum_v2a = {"REAL": np.zeros((10, 10), "float64"), "FAKE": np.zeros((10, 10), "float64")}
    sum_a2v = {"REAL": np.zeros((10, 10), "float64"), "FAKE": np.zeros((10, 10), "float64")}
    n_seen  = {"REAL": 0, "FAKE": 0}

    # (b) per-segment scalar records
    rec = {k: [] for k in ("key", "label_type", "v2a_diag", "a2v_diag",
                            "v2a_ent", "a2v_ent", "v2a_off", "a2v_off", "acc", "n_fake")}

    # (c) bounded exemplar buffers (sorted by V->A entropy)
    real_ex, fake_ex = [], []   # entries carry frames + full maps

    def consider_exemplar(buf, entry, keep_high):
        """Keep top-K by entropy (keep_high=True) or bottom-K (keep_high=False)."""
        buf.append(entry)
        buf.sort(key=lambda e: e["ent"], reverse=keep_high)   # best first
        del buf[n_exemplars:]

    print(f"Streaming ALL '{split}' segments "
          f"(real = 0 fake frames, fake = >= {min_fake_frames} fake frame(s))...")
    with torch.no_grad():
        for b, batch in enumerate(loader):
            if max_batches and b >= max_batches:
                break
            V = batch["frames"].to(device)
            A = batch["audio"].to(device)
            labels = batch["labels"]                        # [B,10] cpu
            logits, V_w, A_w = model(V, A, return_attention=True)
            scores = torch.sigmoid(logits.float()).cpu()    # [B,10]
            preds  = (scores > 0.5).long()
            V_w = V_w.cpu().numpy(); A_w = A_w.cpu().numpy()

            for i in range(V.size(0)):
                lab = labels[i].numpy().astype("int64")
                n_fake = int((lab == 1).sum())
                if n_fake == 0:
                    lt = "REAL"
                elif n_fake >= min_fake_frames:
                    lt = "FAKE"
                else:
                    continue                                # ambiguous, skip

                v2a = V_w[i].astype("float32")
                a2v = A_w[i].astype("float32")
                pr  = preds[i].numpy().astype("int64")
                m   = seg_metrics(v2a, a2v, pr, lab)

                sum_v2a[lt] += v2a; sum_a2v[lt] += a2v; n_seen[lt] += 1
                rec["key"].append(batch["__key__"][i]); rec["label_type"].append(lt)
                rec["v2a_diag"].append(m["v2a_diag"]); rec["a2v_diag"].append(m["a2v_diag"])
                rec["v2a_ent"].append(m["v2a_ent"]);   rec["a2v_ent"].append(m["a2v_ent"])
                rec["v2a_off"].append(m["v2a_off"]);   rec["a2v_off"].append(m["a2v_off"])
                rec["acc"].append(m["acc"]);           rec["n_fake"].append(n_fake)

                # exemplar candidates (only correctly-classified, clear-cut segments)
                entry = {
                    "ent": m["v2a_ent"], "key": batch["__key__"][i], "label_type": lt,
                    "v2a": v2a, "a2v": a2v,
                    "scores": scores[i].numpy().astype("float32"), "preds": pr, "labels": lab,
                }
                if lt == "REAL" and m["acc"] == 100.0:
                    entry["frames"] = denorm_to_uint8(V[i].cpu())
                    consider_exemplar(real_ex, entry, keep_high=True)    # most spread
                elif lt == "FAKE" and m["acc"] >= 70.0:
                    entry["frames"] = denorm_to_uint8(V[i].cpu())
                    consider_exemplar(fake_ex, entry, keep_high=False)   # most collapsed

            if b % 10 == 0:
                print(f"  batch {b}: real={n_seen['REAL']} fake={n_seen['FAKE']}", flush=True)

    total = n_seen["REAL"] + n_seen["FAKE"]
    if total == 0:
        print("ERROR: found no segments — check the split/labels.")
        return
    print(f"\nProcessed {total} segments: {n_seen['REAL']} real + {n_seen['FAKE']} fake.")

    mean_v2a = {lt: (sum_v2a[lt] / max(1, n_seen[lt])).astype("float32") for lt in ("REAL", "FAKE")}
    mean_a2v = {lt: (sum_a2v[lt] / max(1, n_seen[lt])).astype("float32") for lt in ("REAL", "FAKE")}
    exemplars = real_ex + fake_ex

    # ── Save one compressed npz ───────────────────────────────────────────

    out_path = f"{CHECKPOINT_DIR}/attention_data.npz"
    save = dict(
        # averaged heatmaps
        mean_v2a_real=mean_v2a["REAL"], mean_v2a_fake=mean_v2a["FAKE"],
        mean_a2v_real=mean_a2v["REAL"], mean_a2v_fake=mean_a2v["FAKE"],
        n_real=n_seen["REAL"], n_fake=n_seen["FAKE"],
        # per-segment scalar metrics
        m_key=np.array(rec["key"]), m_label_type=np.array(rec["label_type"]),
        m_v2a_diag=np.array(rec["v2a_diag"], "float32"), m_a2v_diag=np.array(rec["a2v_diag"], "float32"),
        m_v2a_ent=np.array(rec["v2a_ent"], "float32"),   m_a2v_ent=np.array(rec["a2v_ent"], "float32"),
        m_v2a_off=np.array(rec["v2a_off"], "float32"),   m_a2v_off=np.array(rec["a2v_off"], "float32"),
        m_acc=np.array(rec["acc"], "float32"),           m_nfake=np.array(rec["n_fake"], "int64"),
    )
    if exemplars:
        save.update(
            ex_v2a=np.stack([e["v2a"] for e in exemplars]),
            ex_a2v=np.stack([e["a2v"] for e in exemplars]),
            ex_scores=np.stack([e["scores"] for e in exemplars]),
            ex_preds=np.stack([e["preds"] for e in exemplars]),
            ex_labels=np.stack([e["labels"] for e in exemplars]),
            ex_frames=np.stack([e["frames"] for e in exemplars]),
            ex_key=np.array([e["key"] for e in exemplars]),
            ex_label_type=np.array([e["label_type"] for e in exemplars]),
        )
    np.savez_compressed(out_path, **save)
    checkpoint_volume.commit()
    size_mb = os.path.getsize(out_path) / 1e6
    print(f"\nSaved {out_path}  ({size_mb:.1f} MB)  "
          f"[{total} segments, {len(exemplars)} exemplars]")
    print("Download it with:")
    print("  modal volume get deepfake-checkpoints /attention_data.npz ./attention_data.npz")


@app.local_entrypoint()
def main(
    split: str = "test",
    checkpoint: str = "best_model.pth",
    min_fake_frames: int = 1,
    n_exemplars: int = 3,
    max_batches: int = 0,
):
    extract.remote(
        split=split, checkpoint=checkpoint,
        min_fake_frames=min_fake_frames, n_exemplars=n_exemplars,
        max_batches=max_batches,
    )
