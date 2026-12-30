"""
Inference-only experiments with the EXISTING checkpoints (no training)
====================================================================================

Runs on Modal (one A10G, a few minutes). Reads the same `deepfake-shards` and
`deepfake-checkpoints` volumes as the original pipeline and writes ONE file:

    /checkpoints/v2_inference_outputs.npz        (on the deepfake-checkpoints volume)

What it records, for every test segment (900 segments = 150 videos x 6):

  [main]            trained full model, normal input
                      - per-frame logits                      -> localization AP, segment AUC
                      - PER-HEAD V->A and A->V attention maps -> per-head analysis, fusion
  [notransformer]   trained ablation model (best_model_notransformer.pth), normal input
                      - per-frame logits                      -> localization AP for the ablation row
  [onetoone]        trained model WITHOUT cross-attention (best_model_onetoone.pth): each video
                      frame is concatenated with the audio of the SAME timestamp
                      - per-frame logits                      -> the "w/o cross-attention" row
  [onetoone_<swap>] the same model under the three audio conditions below (logits only)
  [shuffle_within]  full model, the 10 audio frames of the segment put in a random order
  [shift_same_video]full model, audio taken from ANOTHER segment of the SAME video
                      (same speaker and recording, wrong moment in time)
  [swap_other_video]full model, audio taken from the same segment index of a DIFFERENT video
                      (different speaker and content)
  [opposite_audio]  full model, audio from a segment of the OPPOSITE class in the same video:
                      genuine segments receive manipulated audio and vice versa
  [random_full_s*]  a completely untrained model (random weights), one per seed
  [random_xattn_s*] trained encoders + trained temporal transformer, but the
                      cross-attention block re-initialised at random, one per seed

For every condition we keep the logits and the head-averaged maps; for [main]
we also keep the per-head maps. All maps are stored as float16.

Run (from this folder, with the Modal CLI logged in). One command does everything:
GPU run -> download to results/ -> local analysis:
    modal run modal_inference_experiments.py
On Windows, first run:  set PYTHONUTF8=1   (cmd)   or   $env:PYTHONUTF8 = "1"   (PowerShell)
"""

import modal

app = modal.App("deepfake-v2-inference-experiments")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "torchvision", "Pillow", "numpy")
)

shards_volume     = modal.Volume.from_name("deepfake-shards")
checkpoint_volume = modal.Volume.from_name("deepfake-checkpoints")

SHARD_DIR      = "/shards"
CHECKPOINT_DIR = "/checkpoints"
OUT_NAME       = "v2_inference_outputs.npz"


@app.function(
    image=image,
    gpu="A10G",
    memory=16384,
    volumes={SHARD_DIR: shards_volume, CHECKPOINT_DIR: checkpoint_volume},
    timeout=3600,
)
def run(
    split: str = "test",
    checkpoint: str = "best_model.pth",
    checkpoint_notransformer: str = "best_model_notransformer.pth",
    checkpoint_onetoone: str = "best_model_onetoone.pth",
    n_random_seeds: int = 3,
    seed: int = 0,
):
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

    class FrameClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.final_classification = nn.Linear(768, 1)
            self.dropout              = nn.Dropout(0.3)

        def forward(self, F):
            return self.final_classification(self.dropout(F)).squeeze(-1)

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

    class NoTransformerModel(FullModel):
        def __init__(self):
            nn.Module.__init__(self)
            self.vedio_feature_extractor = VisualFeatureExtractor()
            self.audio_feature_extractor = AudioFeatureExtractor()
            self.cross_attn              = CrossModelAttention_with_OneToMany()
            self.frame_classifier        = FrameClassifier()

        def head(self, F):
            return self.frame_classifier(F)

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

    save = {"keys": np.array(keys), "labels": labels}

    def record(tag, logits, V_w, A_w, keep_heads=False):
        save[f"{tag}_logits"] = logits.astype(np.float32)
        if V_w is not None:
            save[f"{tag}_v2a"] = V_w.mean(1).astype(np.float16)    # head-averaged [S,10,10]
            save[f"{tag}_a2v"] = A_w.mean(1).astype(np.float16)
        if keep_heads:
            save[f"{tag}_v2a_heads"] = V_w.astype(np.float16)       # [S,4,10,10]
            save[f"{tag}_a2v_heads"] = A_w.astype(np.float16)
        p = 1 / (1 + np.exp(-logits))
        print(f"  [{tag}] done  mean p(fake) = {p.mean():.3f}  ({time.time() - t0:.0f}s)", flush=True)

    # Confusion matrices already on record; a mismatch means wrong data or wrong checkpoint.
    EXPECTED = {"main": (7858, 246, 231, 665), "notransformer": (7889, 215, 384, 512),
                "onetoone": (8004, 100, 243, 653)}                 # tn, fp, fn, tp

    def sanity(tag):
        pred = save[f"{tag}_logits"] > 0
        got = tuple(int(((pred == p) & (labels == y)).sum()) for y, p in ((0, 0), (0, 1), (1, 0), (1, 1)))
        if split != "test" or S != 900:
            print(f"  [{tag}] confusion (tn,fp,fn,tp) = {got}  (partial data, not compared)")
            return
        # original evaluation used mixed precision, so a handful of borderline frames may flip
        ok = max(abs(g - e) for g, e in zip(got, EXPECTED[tag])) <= 5
        print(f"  [{tag}] confusion (tn,fp,fn,tp) = {got}  expected {EXPECTED[tag]}  "
              f"{'OK' if ok else '*** MISMATCH - DO NOT USE THESE RESULTS ***'}")

    # ── 1. The three trained models, normal input ─────────────────────────
    model = load(FullModel, checkpoint)
    v, a = encode(model)
    record("main", *fuse(model, v, a), keep_heads=True)
    sanity("main")

    m = load(NoTransformerModel, checkpoint_notransformer)
    record("notransformer", *fuse(m, *encode(m)))
    sanity("notransformer")

    model_1to1 = load(OneToOneModel, checkpoint_onetoone)
    v1, a1 = encode(model_1to1)
    record("onetoone", *fuse(model_1to1, v1, a1))
    sanity("onetoone")

    # ── 2. Audio conditions (full model, and the one-to-one model) ────────
    rng = np.random.default_rng(seed)
    video_of = np.array([k.rsplit("_", 1)[0] for k in keys])
    seg_of   = np.array([int(k.rsplit("_s", 1)[1]) for k in keys])
    index    = {(vv, s): i for i, (vv, s) in enumerate(zip(video_of, seg_of))}
    videos   = sorted(set(video_of))

    # (a) shuffle the 10 audio frames inside each segment (never the identity order)
    perms = []
    for _ in range(S):
        p = rng.permutation(10)
        while (p == np.arange(10)).all():
            p = rng.permutation(10)
        perms.append(p)
    perms = np.stack(perms)
    save["shuffle_within_perm"] = perms
    rows = torch.arange(S).unsqueeze(1)

    # (b) audio from another segment of the SAME video (same speaker, different time)
    src_b = np.array([index.get((video_of[i], (seg_of[i] + 3) % 6), i) for i in range(S)])
    save["shift_same_video_src"] = src_b

    # (c) audio from the same segment index of a DIFFERENT video (different speaker)
    shift = len(videos) // 2
    vid_pos = {vv: j for j, vv in enumerate(videos)}
    src_c = np.array([index.get((videos[(vid_pos[video_of[i]] + shift) % len(videos)], seg_of[i]), i)
                      for i in range(S)])
    save["swap_other_video_src"] = src_c

    # (d) audio from a segment of the opposite class (real <-> fake) in the same video
    is_fake = labels.sum(1) > 0
    src_d = np.arange(S)
    for i in range(S):
        options = np.where((video_of == video_of[i]) & (is_fake != is_fake[i]))[0]
        if len(options):
            src_d[i] = rng.choice(options)
    save["opposite_audio_src"] = src_d

    conditions = {"shuffle_within":   lambda x: x[rows, torch.from_numpy(perms)],
                  "shift_same_video": lambda x: x[torch.from_numpy(src_b)],
                  "swap_other_video": lambda x: x[torch.from_numpy(src_c)],
                  "opposite_audio":   lambda x: x[torch.from_numpy(src_d)]}
    for name, change in conditions.items():
        record(name, *fuse(model, v, change(a)))
        record(f"onetoone_{name}", *fuse(model_1to1, v1, change(a1)))

    # ── 3. Random-weight controls ─────────────────────────────────────────
    for s in range(n_random_seeds):
        torch.manual_seed(1000 + s)
        rand_model = FullModel().to(device).eval()                     # everything random
        record(f"random_full_s{s}", *fuse(rand_model, *encode(rand_model)))

        torch.manual_seed(2000 + s)
        model.cross_attn = CrossModelAttention_with_OneToMany().to(device).eval()  # only x-attn random
        record(f"random_xattn_s{s}", *fuse(model, v, a))

    # ── Save ──────────────────────────────────────────────────────────────
    out_path = f"{CHECKPOINT_DIR}/{OUT_NAME}"
    np.savez_compressed(out_path, **save)
    checkpoint_volume.commit()
    print(f"\nSaved {out_path} ({os.path.getsize(out_path) / 1e6:.1f} MB) in {time.time() - t0:.0f}s")
    with open(out_path, "rb") as f:
        return f.read()


@app.local_entrypoint()
def main(n_random_seeds: int = 3, seed: int = 0):
    import subprocess, sys
    from pathlib import Path

    here = Path(__file__).resolve().parent
    results = here / "results"
    results.mkdir(exist_ok=True)

    data = run.remote(n_random_seeds=n_random_seeds, seed=seed)
    npz = results / OUT_NAME
    npz.write_bytes(data)
    print(f"Saved {npz}\n\nRunning the local analysis...\n", flush=True)

    csv = here.parents[1] / "01_data_preprocessing_stage1_split_selection" / "final_test.csv"
    subprocess.run([sys.executable, str(here / "analyze_inference.py"), str(npz), str(csv)], check=True)
