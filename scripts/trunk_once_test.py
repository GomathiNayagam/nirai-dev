"""Option 3, first zero-training test: run the FROZEN v4 convolution stack ONCE over the whole read, then pool windows of frames, instead of re-running it on every 2000-sample window (stride 500).
Reports (a) cosine between the run-once embedding and the real v4 embedding of the same window, (b) time per 1,000 reads for both, (c) whether nearest-neighbour agreement holds.
usage: trunk_once_test.py [NREADS]   v4 weights are only read, never changed."""
import os, sys, time, numpy as np, torch, torch.nn.functional as F, pod5
torch.set_num_threads(4)
sys.path.insert(0, os.path.expanduser('~/nirai')); from nirai.seeder import load_encoder, normalize
net = load_encoder(os.path.expanduser('~/nirai/nirai/data/seeder_v4.pt')); conv = net.f[:15]; lin = net.f[17]   # 5 x (conv, bn, gelu); pool; flatten; linear
N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
sigs = []
with pod5.Reader(os.path.expanduser('~/rawsamble_work/kpc2_pool/pooled.pod5')) as rd:
    for rec in rd.reads():
        if len(rec.signal) >= 20000: sigs.append(normalize(rec.signal.astype(np.float32)).astype(np.float32))
        if len(sigs) >= N: break
print(f'{len(sigs)} reads, mean {np.mean([len(s) for s in sigs]):.0f} samples')
STEP = 480; WIN = 2016   # 480 = 15 frames of 32 samples; window 63 frames
def v4(sig):
    st = list(range(0, len(sig) - 2000 + 1, 500)); x = torch.tensor(np.stack([sig[a:a + 2000] for a in st]))[:, None]
    with torch.no_grad(): return st, torch.cat([net(x[i:i + 256]) for i in range(0, len(x), 256)])
def once(sig):
    x = torch.tensor(sig)[None, None]
    with torch.no_grad():
        f = conv(x)[0]; T = f.shape[1]; st = list(range(0, T - 63 + 1, 15))     # frames
        w = torch.stack([F.adaptive_avg_pool1d(f[:, a:a + 63][None], 8)[0].flatten() for a in st])
        return [a * 32 for a in st], F.normalize(lin(w), dim=1)
t = time.time(); A = [v4(s) for s in sigs]; ta = time.time() - t
t = time.time(); B = [once(s) for s in sigs]; tb = time.time() - t
print(f'v4 windows: {ta:.1f}s for {len(sigs)} reads, {sum(len(a[0]) for a in A)} windows | run-once: {tb:.1f}s, {sum(len(b[0]) for b in B)} windows | speed-up {ta/tb:.2f}x')
# fidelity: v4 embedding of the very same window vs run-once embedding
cos = []; 
for s, (st, E) in zip(sigs[:100], B[:100]):
    idx = [i for i in range(0, len(st), 3) if st[i] + 2000 <= len(s)]; x = torch.tensor(np.stack([s[st[i]:st[i] + 2000] for i in idx]))[:, None]
    with torch.no_grad(): ref = net(x)
    cos += (ref * E[idx]).sum(1).tolist()
cos = np.array(cos); print(f'cosine run-once vs v4 on same window: mean {cos.mean():.3f} median {np.median(cos):.3f} p5 {np.percentile(cos,5):.3f} p1 {np.percentile(cos,1):.3f}')
# retrieval agreement: bank = all run-once windows of reads 0..N/2 ; query = windows of other reads from same pool, compare top-1 sets of v4 vs run-once on the same query windows
bankA = torch.cat([a[1] for a in A[:N//2]]); bankB = torch.cat([b[1] for b in B[:N//2]]); agree = []; 
for k in range(N//2, min(N, N//2 + 60)):
    qa, qb = A[k][1], B[k][1]
    if len(qa) < 3: continue
    ia = (qa @ bankA.T).topk(5, dim=1).indices; ib = (qb[:len(qa)] @ bankB.T).topk(5, dim=1).indices
    # windows differ in position (stride 500 vs 480): compare only coarse: fraction of queries where top-1 reads agree
    ra = np.searchsorted(np.cumsum([len(a[1]) for a in A[:N//2]]), ia[:, 0].numpy(), 'right'); rb = np.searchsorted(np.cumsum([len(b[1]) for b in B[:N//2]]), ib[:, 0].numpy(), 'right')
    m = min(len(ra), len(rb)); agree.append((ra[:m] == rb[:m]).mean())
print(f'top-1 neighbour read agreement (rough, window positions differ slightly): {np.mean(agree):.2f}')
print('TRUNK_ONCE_DONE')
