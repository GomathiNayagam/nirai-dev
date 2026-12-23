"""speed ceiling of smaller / low-precision Stack networks (random weights, speed only; int8 = real weights). 32 windows x 4 reads, 4 threads"""
import os, sys, time, copy, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.expanduser('~/nirai')); import nirai.stack as ST
torch.set_num_threads(4); net = ST.StackNet(True); net.load_state_dict(torch.load(ST.READ_WEIGHTS, map_location='cpu')); net.eval()
x = torch.randn(32, 4, 1000); m = torch.ones(32, 4, dtype=torch.bool); c = torch.zeros(32, 4, 2)
def tm(f, k=15):
    with torch.no_grad():
        for _ in range(3): f()
        t = []
        for _ in range(k): a = time.time(); f(); t.append(time.time() - a)
    return sorted(t)[k // 2] * 1e3 / 32
e = lambda: net.enc(x.reshape(-1, 1, 1000)); h = torch.randn(32, 250, 128)
print(f'current whole net {tm(lambda: net(x, m, c)):.2f} ms/window; encoder on 4 reads {tm(e):.2f}; GRU {tm(lambda: net.rnn(h)):.2f}')
q = torch.ao.quantization.quantize_dynamic(copy.deepcopy(net), {nn.GRU, nn.Linear}, dtype=torch.qint8); print(f'int8 GRU+linear {tm(lambda: q(x, m, c)):.2f}')
for H, L in ((96, 2), (64, 2), (128, 1), (64, 1)): g = nn.GRU(128, H, L, batch_first=True, bidirectional=True).eval(); print(f'GRU hidden {H} x{L}: {tm(lambda: g(h)):.2f}')
g = nn.GRU(128, 128, 2, batch_first=True, bidirectional=True).eval(); h2 = torch.randn(32, 167, 128); print(f'GRU 128x2 on 167 frames (stride 6): {tm(lambda: g(h2)):.2f}')
def sep(n, k, c=128): return nn.Sequential(*[nn.Sequential(nn.Conv1d(c, c, k, 1, k // 2, groups=c), nn.Conv1d(c, c, 1), nn.BatchNorm1d(c), nn.GELU()) for _ in range(n)]).eval()
ht = h.transpose(1, 2)
for n, k in ((6, 15), (8, 25)): s = sep(n, k); print(f'separable conv x{n}, kernel {k}: {tm(lambda: s(ht)):.2f}')
for w in ((16, 32, 64), (16, 48, 128)): en = nn.Sequential(nn.Conv1d(1, w[0], 9, 1, 4), nn.GELU(), nn.Conv1d(w[0], w[1], 9, 2, 4), nn.GELU(), nn.Conv1d(w[1], w[2], 9, 2, 4), nn.GELU()).eval(); print(f'encoder widths {w} on 4 reads: {tm(lambda: en(x.reshape(-1, 1, 1000))):.2f}')
