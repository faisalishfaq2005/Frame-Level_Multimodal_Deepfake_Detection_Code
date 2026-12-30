"""
Attention controls on the EXISTING attention_data.npz.
No GPU, no Modal, no retraining. Runs in seconds on CPU.

Tests: video-cluster bootstrap CI, within-video paired test, dose-response,
per-manipulation-type AUC, per-segment-position AUC, entropy vs. model errors.

Usage (from this folder):
  python analyze_attention_controls.py \
      ../attention_data.npz \
      ../../01_data_preprocessing_stage1_split_selection/final_test.csv \
      > results/attention_controls.txt
"""
import sys, ast, numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
NPZ, CSV = sys.argv[1], sys.argv[2]
d = np.load(NPZ)
df = pd.DataFrame({k[2:]: d[k] for k in d.files if k.startswith('m_')})
df['vid'] = df.key.str.rsplit('_', n=1).str[0].str.replace('test_', '') + '.mp4'
df['seg'] = df.key.str.rsplit('_', n=1).str[1].str[1:].astype(int)
df['y'] = (df.label_type == 'FAKE').astype(int)
meta = pd.read_csv(CSV)
meta = meta[['file', 'modify_video', 'modify_audio', 'duration', 'fake_periods']]
df = df.merge(meta, left_on='vid', right_on='file', how='left')
print('merged missing:', df.modify_video.isna().sum())
def mtype(r):
    return {(True, True): 'both', (True, False): 'visual-only', (False, True): 'audio-only'}.get((r.modify_video, r.modify_audio), 'none')
df['mtype'] = df.apply(mtype, axis=1)
print('\nVideos by type:', df.drop_duplicates('vid').mtype.value_counts().to_dict())
# fake duration
fp = df.drop_duplicates('vid').fake_periods.apply(ast.literal_eval)
fl = [b - a for p in fp for a, b in p]
print('fake period length s: mean %.3f median %.3f min %.3f' % (np.mean(fl), np.median(fl), np.min(fl)))
dur = df.drop_duplicates('vid').duration
print('video dur: mean %.2f; frame gap mean %.3f s; segment span mean %.2f s' % (dur.mean(), (dur/60).mean(), (dur/6).mean()))

y = df.y.values; e = df.v2a_ent.values
print('\n[1] Segment AUC (fake -> low entropy): %.3f' % roc_auc_score(y, -e))
# cluster bootstrap over videos
rng = np.random.default_rng(0); vids = df.vid.unique(); g = {v: i for v, i in df.groupby('vid').groups.items()}
aucs = []
for _ in range(2000):
    s = rng.choice(vids, len(vids)); idx = np.concatenate([g[v] for v in s])
    if df.y.values[idx].min() == df.y.values[idx].max(): continue
    aucs.append(roc_auc_score(df.y.values[idx], -df.v2a_ent.values[idx]))
print('    video-cluster bootstrap 95%% CI: [%.3f, %.3f]' % tuple(np.percentile(aucs, [2.5, 97.5])))

# within-video paired test
pv = df.groupby(['vid', 'y']).v2a_ent.mean().unstack().dropna()
w = stats.wilcoxon(pv[1], pv[0])
print('[2] Within-video paired (n=%d videos with both): real %.3f vs fake %.3f, fake lower in %d/%d, Wilcoxon p=%.2e' %
      (len(pv), pv[0].mean(), pv[1].mean(), (pv[1] < pv[0]).sum(), len(pv), w.pvalue))
# video-level independent stats
print('    within-video AUC per video (fraction videos where all fake segs < all real segs etc.)')
wa = []
for v, gg in df.groupby('vid'):
    if gg.y.nunique() == 2: wa.append(roc_auc_score(gg.y, -gg.v2a_ent))
print('    mean within-video AUC: %.3f (n=%d)' % (np.mean(wa), len(wa)))

# dose response
f = df[df.y == 1]
r = stats.spearmanr(f.nfake, f.v2a_ent)
print('\n[3] Dose-response among fake segs: Spearman rho(n_fake, entropy)=%.3f p=%.1e' % (r.correlation, r.pvalue))
print(df.assign(bin=pd.cut(df.nfake, [-1, 0, 2, 4, 10], labels=['0', '1-2', '3-4', '5-10'])).groupby('bin', observed=True).v2a_ent.agg(['mean', 'std', 'count']).round(3))

# per manipulation type
print('\n[4] Per manipulation type (fake segs vs real segs from same type videos):')
for t, gg in df.groupby('mtype'):
    if gg.y.nunique() < 2: continue
    print('  %-12s nReal=%3d nFake=%3d  ent real %.3f fake %.3f  AUC %.3f | A2V-diag AUC %.3f | seg acc fake %.1f' % (
        t, (gg.y == 0).sum(), (gg.y == 1).sum(), gg[gg.y == 0].v2a_ent.mean(), gg[gg.y == 1].v2a_ent.mean(),
        roc_auc_score(gg.y, -gg.v2a_ent), roc_auc_score(gg.y, gg.a2v_diag), gg[gg.y == 1].acc.mean()))
# real segments only: does entropy differ by video type (sanity: real segs in audio-only vs visual-only videos)
print('  real-seg entropy by type:', df[df.y == 0].groupby('mtype').v2a_ent.mean().round(3).to_dict())

# segment position confound
print('\n[5] Segment index distribution of fake segs:', df[df.y == 1].seg.value_counts().sort_index().to_dict())
print('    AUC within each segment index:', {s: round(roc_auc_score(gg.y, -gg.v2a_ent), 3) for s, gg in df.groupby('seg') if gg.y.nunique() == 2})

# entropy vs model correctness for fake segs
print('\n[6] Fake segs: entropy for well-detected (acc>=90) %.3f vs poorly (acc<70) %.3f; Spearman(acc, ent)=%.3f' % (
    f[f.acc >= 90].v2a_ent.mean(), f[f.acc < 70].v2a_ent.mean(), stats.spearmanr(f.acc, f.v2a_ent).correlation))
print('    real segs: entropy acc==100 %.3f vs acc<100 %.3f (n=%d)' % (df[(df.y==0)&(df.acc==100)].v2a_ent.mean(), df[(df.y==0)&(df.acc<100)].v2a_ent.mean(), ((df.y==0)&(df.acc<100)).sum()))
print('    max entropy ln10 = %.3f' % np.log(10))
for c in ['v2a_ent', 'a2v_ent', 'v2a_diag', 'a2v_diag']:
    print('   ', c, 'AUC %.3f' % max(roc_auc_score(y, df[c]), roc_auc_score(y, -df[c])))
