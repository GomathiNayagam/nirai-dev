import torch, time, torch.nn as nn
torch.set_num_threads(4); x = torch.randn(1, 1, 109000)
def enc(ws, ks, st):
    L = []; c = 1
    for o, k, s in zip(ws, ks, st): L += [nn.Conv1d(c, o, k, s, k // 2), nn.BatchNorm1d(o), nn.GELU()]; c = o
    return nn.Sequential(*L).eval()
for t, a in {'current v4': ((32, 64, 96, 128, 128), (9, 9, 9, 9, 5), (2,) * 5), 'half width': ((16, 32, 48, 64, 128), (9, 9, 9, 9, 5), (2,) * 5), 'stride 4 first, same width': ((32, 64, 96, 128), (9, 9, 9, 9), (4, 2, 2, 2)), 'stride 4 first, half width': ((16, 48, 64, 128), (9, 9, 9, 5), (4, 2, 2, 2))}.items():
    n = enc(*a); T = []
    with torch.no_grad():
        for _ in range(25): s = time.time(); n(x); T.append(time.time() - s)
    print(f'{t}: {sorted(T)[12]*1e3:.1f} ms per 109k-sample read')
