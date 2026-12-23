"""Pilot: half-width student of the frozen v4 seeder encoder (distillation, no labels). Convolutions run once per segment and windows are pooled as in the release (run-once), teacher and student see the same augmented signal.
Loss = (1 - cosine to the v4 vector) + similarity structure (student x student vs teacher x teacher). Not used for training: K. pneumoniae, K. variicola, S. dysgalactiae, S. aureus (validation only). usage: train.py STEPS"""
import os, sys, glob, time, pickle, threading, queue, numpy as np, pod5, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.expanduser('~/nirai')); import nirai.seeder as SD; from student import Student, embed_windows
STEPS = int(sys.argv[1]); NR = int(os.environ.get('NR', 2500)); torch.set_num_threads(14); torch.manual_seed(0); rng = np.random.default_rng(0); SEG = 16000; B = 32; R = os.path.expanduser('~/rawsamble_work/')
P = lambda *a: print(*a, flush=True)
SRC = {'salmonella': 'varied/SALM_10708', 'listeria': 'varied/LIVAN_19119', 'cjejuni': 'varied/CJEJ_33560', 'mtb': 'varied/MTB_AMtb1', 'ecoli': 'varied/ECOLI_25922', 'vibrio': 'melb2/raw', 'human': 'varied/HG002_ALL', 'VAL_saureus': 'varied/SAUR_BPH2947'}
def load(d, n):
    fs = sorted(glob.glob(R + d + '/**/*.pod5', recursive=True)); fs = [fs[i] for i in np.random.default_rng(1).permutation(len(fs))]; per = -(-n // min(len(fs), 12)); out = []
    for f in fs:
        k = 0
        try:
            with pod5.Reader(f) as rd:
                for r in rd.reads():
                    if r.num_samples < 27000: continue
                    x = SD.normalize(r.signal); a = int(rng.integers(0, max(1, len(x) - 120000 + 1))); out.append(x[a:a + 120000]); k += 1
                    if k >= per or len(out) >= n: break
        except Exception as e: P('skip', os.path.basename(f), repr(e)[:80])
        if len(out) >= n: break
    return out
t0 = time.time(); D = {k: load(v, NR if k[:3] != 'VAL' else 300) for k, v in SRC.items()}
for k, v in D.items(): P(f'{k}: {len(v)} reads, {sum(map(len, v))/1e6:.0f} M samples')
P(f'loaded {time.time()-t0:.0f} s'); KEYS = [k for k in D if k[:3] != 'VAL' and len(D[k])]
def seg(k, g, aug=True):
    x = D[k][g.integers(len(D[k]))]; f = float(np.exp(g.uniform(np.log(.65), np.log(1.6)))) if aug and g.random() < .5 else 1.0; L = int(SEG * f); a = int(g.integers(0, len(x) - L + 1)); y = x[a:a + L].astype(np.float32)
    if f != 1.0: y = np.interp(np.linspace(0, L - 1, SEG), np.arange(L), y).astype(np.float32)
    if aug and g.random() < .5: y = y + g.normal(0, g.uniform(0, .5), SEG).astype(np.float32)
    return y
def batch(g): return torch.from_numpy(np.stack([seg(KEYS[i % len(KEYS)], g) for i in range(B)]))[:, None]
Q = queue.Queue(12)
def work(s):
    g = np.random.default_rng(100 + s)
    while True: Q.put(batch(g))
for i in range(4): threading.Thread(target=work, args=(i,), daemon=True).start()
T = SD.load_encoder(); S = Student(); P('parameters: v4', sum(p.numel() for p in T.parameters()), 'student', sum(p.numel() for p in S.parameters()))
gv = np.random.default_rng(7); XV = torch.from_numpy(np.stack([seg('VAL_saureus', gv, False) for _ in range(128)]))[:, None]
with torch.no_grad(): TV = embed_windows(T, XV)
def val():
    S.eval()
    with torch.no_grad(): e = embed_windows(S, XV)
    S.train(); c = (e * TV).sum(1); return f'val (S. aureus) cosine mean {c.mean():.3f}, lowest 5% {c.quantile(.05):.3f}'
opt = torch.optim.AdamW(S.parameters(), 3e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=STEPS, pct_start=.1); t1 = time.time(); S.train()
for st in range(STEPS):
    x = Q.get()
    with torch.no_grad(): t = embed_windows(T, x)
    e = embed_windows(S, x); c = 1 - (e * t).sum(1).mean(); i = torch.randperm(len(e))[:512]; ss = ((e[i] @ e[i].T - t[i] @ t[i].T) ** 2).mean(); loss = c + 5 * ss
    opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    if st % 250 == 0 or st == STEPS - 1: P(f'step {st} cosine {1-c.item():.3f} sim-mse {ss.item():.4f} | {val()} | {time.time()-t1:.0f} s'); torch.save(S.state_dict(), 'student_half_ckpt.pt')
torch.save(S.state_dict(), 'student_half.pt'); P('TRAINDONE')
