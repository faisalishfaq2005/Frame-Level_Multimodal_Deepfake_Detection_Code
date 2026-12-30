"""
Do the findings hold at every training epoch? (inference only, no training)
==========================================================================================

Runs the full model (cross-attention) and the one-to-one model (same-timestamp fusion) from
every saved epoch, plus the two best checkpoints used in the paper, on the 150 test videos.

For each checkpoint it combines the faces of every segment with the audio of:
  - every segment of the SAME video (all 6 x 6 pairs; the matching pair is the normal input)
  - the same segment index in 5 random OTHER videos
so face exchange and audio exchange are measured on the same segments, with no random
choice of partner inside a video.

Needs the per-epoch checkpoints written by 06_training (not included in this repository).
Run from this folder (on Windows, first set PYTHONUTF8=1):
    modal run modal_epoch_checks.py
It downloads results/v2_epoch_checks.npz and then runs analyze_epochs.py.

For the extra model with residual connection and positional encoding (after modal_train_residual_pe.py):
    modal run modal_epoch_checks.py --models respe
This writes a separate file, results/v2_epoch_checks_respe.npz, and analyses all models together.
"""

import modal

app = modal.App("deepfake-v2-epoch-checks")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "torchvision", "Pillow", "numpy")
)

shards_volume     = modal.Volume.from_name("deepfake-shards")
checkpoint_volume = modal.Volume.from_name("deepfake-checkpoints")

SHARD_DIR      = "/shards"
CHECKPOINT_DIR = "/checkpoints"


def out_name(models):
    return "v2_epoch_checks.npz" if models == "full,one" else f"v2_epoch_checks_{models.replace(',', '_')}.npz"


@app.function(
    image=image,
    gpu="A10G",
    memory=16384,
    volumes={SHARD_DIR: shards_volume, CHECKPOINT_DIR: checkpoint_volume},
    timeout=3600,
)
def run(split: str = "test", epochs: int = 7, n_other: int = 5, seed: int = 0, models: str = "full,one"):
    import io, os, glob, math, tarfile, time
    from collections import defaultdict
    import numpy as np
    import torch
    import torch.nn as nn
    import torchvision
    from PIL import Image
    from torchvision.transforms.functional import pil_to_tensor

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Model definitions: parameter names identical to 06_training ───────
    class VisualFeatureExtractor(nn.Module):
        def __init__(self):
            super().__init__()
            self.efficientnet_b1 = torchvision.models.efficientnet_b1(weights=None).features
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.linear  = nn.Linear(1280, 768)
            self.dropout = nn.Dropout(0.1)

        def forward(self, x):
            x = self.avgpool(self.efficientnet_b1(x)).flatten(1)
            return self.dropout(self.linear(x))

    class AudioFeatureExtractor(nn.Module):
        def __init__(self):
            super().__init__()
            self.feature_extractor = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1),  nn.BatchNorm2d(32),  nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),  nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.fc      = nn.Linear(128, 768)
            self.dropout = nn.Dropout(0.2)

        def forward(self, x):
            x = self.feature_extractor(x).view(x.size(0), -1)
            return self.dropout(self.fc(x))

    class CrossModelAttention_with_OneToMany(nn.Module):
        """Same parameters as the trained block; also returns PER-HEAD weights."""
        def __init__(self, in_dim=768):
            super().__init__()
            self.Multi_Head_attention_Vedio_to_Audio = nn.MultiheadAttention(768, num_heads=4, batch_first=True, dropout=0.1)
            self.Multi_Head_attention_Audio_to_Vedio = nn.MultiheadAttention(768, num_heads=4, batch_first=True, dropout=0.1)
            self.video_norm  = nn.LayerNorm(768)
            self.audio_norm  = nn.LayerNorm(768)
            self.linear_proj = nn.Linear(in_dim * 2, in_dim)
            self.dropout     = nn.Dropout(0.2)

        def forward(self, v, a):
            v = self.video_norm(v)
            a = self.audio_norm(a)
            V_attn, V_w = self.Multi_Head_attention_Vedio_to_Audio(
                query=v, key=a, value=a, need_weights=True, average_attn_weights=False)
            A_attn, A_w = self.Multi_Head_attention_Audio_to_Vedio(
                query=a, key=v, value=v, need_weights=True, average_attn_weights=False)
            F = self.dropout(self.linear_proj(torch.cat([V_attn, A_attn], dim=-1)))
            return F, V_w, A_w                       # V_w, A_w: [B, heads, 10, 10]

    def sinusoidal_pe(max_len, dim):
        pos = torch.arange(0, max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2) * -(math.log(10000.0) / dim))
        pe = torch.zeros(max_len, dim)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe

    class TemporalTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("positional_embeddings", sinusoidal_pe(200, 768).unsqueeze(0))
            layer = nn.TransformerEncoderLayer(d_model=768, nhead=4, dim_feedforward=768 * 4,
                                               dropout=0.2, batch_first=True)
            self.TransformerEncoder   = nn.TransformerEncoder(layer, num_layers=2)
            self.final_classification = nn.Linear(768, 1)
            self.dropout              = nn.Dropout(0.3)

        def forward(self, F):
            F = F + self.positional_embeddings[:, :F.size(1), :]
            return self.final_classification(self.dropout(self.TransformerEncoder(F))).squeeze(-1)

    class FullModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.vedio_feature_extractor = VisualFeatureExtractor()
            self.audio_feature_extractor = AudioFeatureExtractor()
            self.cross_attn              = CrossModelAttention_with_OneToMany()
            self.temporal_transformer    = TemporalTransformer()

        def head(self, F):
            return self.temporal_transformer(F)

        def fuse(self, v, a):
            """Everything after the encoders: per-frame features -> logits + maps."""
            F, V_w, A_w = self.cross_attn(v, a)
            return self.head(F), V_w, A_w

    class CrossModelAttention_Residual_PE(CrossModelAttention_with_OneToMany):
        """Must match modal_train_residual_pe.py: positional encoding + residual path."""
        def __init__(self, in_dim=768):
            super().__init__(in_dim)
            self.register_buffer("fusion_positional_embeddings", sinusoidal_pe(200, 768).unsqueeze(0))

        def forward(self, v_raw, a_raw):
            pos = self.fusion_positional_embeddings[:, :v_raw.size(1), :]
            v, a = self.video_norm(v_raw) + pos, self.audio_norm(a_raw) + pos
            V_attn, V_w = self.Multi_Head_attention_Vedio_to_Audio(
                query=v, key=a, value=a, need_weights=True, average_attn_weights=False)
            A_attn, A_w = self.Multi_Head_attention_Audio_to_Vedio(
                query=a, key=v, value=v, need_weights=True, average_attn_weights=False)
            F = self.dropout(self.linear_proj(torch.cat([v_raw + V_attn, a_raw + A_attn], dim=-1)))
            return F, V_w, A_w

    class OneToOneFusion(nn.Module):
        """No attention: concatenate same-timestamp features and project."""
        def __init__(self, in_dim=768):
            super().__init__()
            self.linear_proj = nn.Linear(in_dim * 2, in_dim)
            self.dropout     = nn.Dropout(0.2)

        def forward(self, v, a):
            return self.dropout(self.linear_proj(torch.cat([v, a], dim=-1))), None, None

    class OneToOneModel(FullModel):
        def __init__(self):
            super().__init__()
            self.cross_attn = OneToOneFusion()

    class ResidualPEModel(FullModel):
        def __init__(self):
            super().__init__()
            self.cross_attn = CrossModelAttention_Residual_PE()

    # ── Load every test segment into memory once (~1.5 GB as uint8) ───────
    image_mean = torch.tensor([0.5516350130830051, 0.3650281895613329, 0.32809182228818917]).view(1, 1, 3, 1, 1)
    image_std  = torch.tensor([0.17502824654238852, 0.13733591690604727, 0.1329755471196163]).view(1, 1, 3, 1, 1)

    urls = sorted(glob.glob(f"{SHARD_DIR}/{split}-*.tar"))
    if not urls:
        raise RuntimeError(f"No shards for split '{split}' in {SHARD_DIR}: {sorted(os.listdir(SHARD_DIR))}")

    keys, frames, audio, labels = [], [], [], []
    for url in urls:
        samples = defaultdict(dict)                  # key -> {"frame00.jpg": bytes, ...}
        with tarfile.open(url) as tar:
            for member in tar:
                if member.isfile():
                    key, field = member.name.split(".", 1)
                    samples[key][field] = tar.extractfile(member).read()
        for key, s in samples.items():
            keys.append(key)
            frames.append(torch.stack([
                pil_to_tensor(Image.open(io.BytesIO(s[f"frame{i:02d}.jpg"])).convert("RGB")) for i in range(10)]))
            audio.append(torch.from_numpy(np.load(io.BytesIO(s["audio.npy"])).astype(np.float32)))
            labels.append(np.load(io.BytesIO(s["labels.npy"])).astype(np.int64))
    frames = torch.stack(frames)                     # [S,10,3,224,224] uint8
    audio  = torch.stack(audio)                      # [S,10,1,128,64]  float32
    labels = np.stack(labels)                        # [S,10]
    S = len(keys)
    print(f"Loaded {S} segments in {time.time() - t0:.0f}s; fake frames = {int(labels.sum())}")

    # Encoders treat every frame independently (eval mode), so features are computed once
    # per model and the audio conditions only re-index them.
    @torch.no_grad()
    def encode(model):
        vs, as_ = [], []
        for i in range(0, S, 32):
            V = frames[i:i + 32].to(device, non_blocking=True).float().div_(255.0)
            V = (V - image_mean.to(device)) / image_std.to(device)
            A = audio[i:i + 32].to(device, non_blocking=True)
            B = V.shape[0]
            vs.append(model.vedio_feature_extractor(V.flatten(0, 1)).view(B, 10, -1))
            as_.append(model.audio_feature_extractor(A.flatten(0, 1)).view(B, 10, -1))
        return torch.cat(vs), torch.cat(as_)

    @torch.no_grad()
    def fuse(model, v, a):
        """Returns logits [S,10] and per-head maps [S,H,10,10] (None if no attention)."""
        parts = [model.fuse(v[i:i + 64], a[i:i + 64]) for i in range(0, S, 64)]
        return [None if col[0] is None else torch.cat(col).float().cpu().numpy() for col in zip(*parts)]

    def load(model_cls, name):
        path = f"{CHECKPOINT_DIR}/{name}"
        if not os.path.exists(path):
            raise RuntimeError(f"Checkpoint not found: {path}; have {os.listdir(CHECKPOINT_DIR)}")
        m = model_cls()
        m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))   # strict: names must match
        return m.to(device).eval()

    # ── Which audio goes with which faces ─────────────────────────────────
    video_of = np.array([k.rsplit("_", 1)[0] for k in keys])
    seg_of   = np.array([int(k.rsplit("_s", 1)[1]) for k in keys])
    index    = {(v, s): i for i, (v, s) in enumerate(zip(video_of, seg_of))}
    videos   = sorted(set(video_of))
    if S != 6 * len(videos):
        raise RuntimeError(f"Expected 6 segments per video, got {S} segments for {len(videos)} videos")

    same_src = np.array([[index[(video_of[i], s)] for s in range(6)] for i in range(S)])      # [S,6]
    rng = np.random.default_rng(seed)
    n_other = min(n_other, len(videos) - 1)
    partners = {v: rng.choice([u for u in videos if u != v], n_other, replace=False) for v in videos}
    other_src = np.array([[index[(u, seg_of[i])] for u in partners[video_of[i]]] for i in range(S)])
    save = {"keys": np.array(keys), "labels": labels, "same_src": same_src, "other_src": other_src}

    def entropy(w):
        """[B,heads,10,10] -> mean row entropy of the head-averaged map [B]"""
        w = w.float().mean(1)
        return -(w * torch.log(w + 1e-10)).sum(-1).mean(-1)

    def diagonal(w):
        """[B,heads,10,10] -> mean attention on the same-timestamp frame [B]"""
        return torch.diagonal(w.float().mean(1), dim1=-2, dim2=-1).mean(-1)

    @torch.no_grad()
    def pairs(model, v, a, src):
        """Faces of segment i with audio of segment src[i,k] -> logits [S,K,10], entropies [S,K]."""
        K = src.shape[1]
        face = torch.arange(S).repeat_interleave(K).to(device)
        aud  = torch.from_numpy(src.reshape(-1)).to(device)
        L, Hv, Ha, Dv = [], [], [], []
        for i in range(0, S * K, 256):
            z, V_w, A_w = model.fuse(v[face[i:i + 256]], a[aud[i:i + 256]])
            L.append(z.float().cpu())
            if V_w is not None:
                Hv.append(entropy(V_w).cpu()); Ha.append(entropy(A_w).cpu()); Dv.append(diagonal(V_w).cpu())
        f = lambda x: torch.cat(x).numpy().reshape(S, K).astype(np.float32) if x else None
        return torch.cat(L).numpy().reshape(S, K, 10).astype(np.float32), f(Hv), f(Ha), f(Dv)

    # Confusion matrices on record for the two best checkpoints (tn, fp, fn, tp)
    EXPECTED = {"full_best": (7858, 246, 231, 665), "one_best": (8004, 100, 243, 653)}

    KNOWN = {"full": (FullModel, ""), "one": (OneToOneModel, "_onetoone"), "respe": (ResidualPEModel, "_respe")}
    wanted = [m.strip() for m in models.split(",")]
    jobs = [(f"{m}_best", KNOWN[m][0], f"best_model{KNOWN[m][1]}.pth") for m in wanted]
    jobs += [(f"{m}_e{e}", KNOWN[m][0], f"epoch_{e}{KNOWN[m][1]}.pth") for e in range(1, epochs + 1) for m in wanted]

    for tag, cls, name in jobs:
        if not os.path.exists(f"{CHECKPOINT_DIR}/{name}"):
            print(f"  [{tag}] {name} not found, skipped")
            continue
        model = load(cls, name)
        v, a = encode(model)
        for kind, src in (("same", same_src), ("other", other_src)):
            z, Hv, Ha, Dv = pairs(model, v, a, src)
            save[f"{tag}_{kind}_logits"] = z
            if Hv is not None:
                save[f"{tag}_{kind}_Hv2a"], save[f"{tag}_{kind}_Ha2v"] = Hv, Ha
                save[f"{tag}_{kind}_Dv2a"] = Dv
        normal = save[f"{tag}_same_logits"][np.arange(S), seg_of]
        pred = normal > 0
        got = tuple(int(((pred == p) & (labels == y)).sum()) for y, p in ((0, 0), (0, 1), (1, 0), (1, 1)))
        note = ""
        if tag in EXPECTED and split == "test" and S == 900:
            ok = max(abs(g - x) for g, x in zip(got, EXPECTED[tag])) <= 5
            note = f"expected {EXPECTED[tag]}  " + ("OK" if ok else "*** MISMATCH - DO NOT USE THESE RESULTS ***")
        print(f"  [{tag}] (tn,fp,fn,tp) = {got}  {note}  ({time.time() - t0:.0f}s)", flush=True)
        del model, v, a

    out_path = f"{CHECKPOINT_DIR}/{out_name(models)}"
    np.savez_compressed(out_path, **save)
    checkpoint_volume.commit()
    print(f"\nSaved {out_path} ({os.path.getsize(out_path) / 1e6:.1f} MB) in {time.time() - t0:.0f}s")
    with open(out_path, "rb") as f:
        return f.read()


@app.local_entrypoint()
def main(epochs: int = 7, n_other: int = 5, seed: int = 0, models: str = "full,one"):
    import subprocess, sys
    from pathlib import Path

    here = Path(__file__).resolve().parent
    results = here / "results"
    results.mkdir(exist_ok=True)
    data = run.remote(epochs=epochs, n_other=n_other, seed=seed, models=models)
    npz = results / out_name(models)
    npz.write_bytes(data)
    print(f"Saved {npz}\n\nRunning the local analysis...\n", flush=True)
    csv = here.parents[1] / "01_data_preprocessing_stage1_split_selection" / "final_test.csv"
    subprocess.run([sys.executable, str(here / "analyze_epochs.py"), str(results / "v2_epoch_checks.npz"), str(csv)]
                   + ([str(npz)] if models != "full,one" else []), check=True)
