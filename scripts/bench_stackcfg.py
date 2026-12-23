import re, time, torch, torch.nn as nn, torch.nn.functional as F, numpy as np
src = open('/home/sgomathi/thusumbu_repo/scripts/multiread_cost.py').read(); s0 = src.index('class NetC'); s1 = src.index('def cfeat'); exec(src[s0:s1])
torch.set_num_threads(4); T = 1000
def bench(wd, N, B, train=False, reps=3):
    net = NetC(True, wd); x = torch.randn(B, N, T); m = torch.ones(B, N, dtype=torch.bool); cf = torch.zeros(B, N, 2)
    if train:
        net.train(); opt = torch.optim.AdamW(net.parameters(), 1e-3); y = torch.randint(1, 5, (B, 90))
        def step():
            lp = net(x, m, cf); loss = F.ctc_loss(lp.transpose(0, 1), y, torch.full((B,), lp.shape[1], dtype=torch.long), torch.full((B,), 90, dtype=torch.long), zero_infinity=True); opt.zero_grad(); loss.backward(); opt.step()
        step(); t = time.time(); [step() for _ in range(reps)]; return (time.time() - t) / reps
    net.eval()
    with torch.no_grad():
        net(x, m, cf); t = time.time(); [net(x, m, cf) for _ in range(reps)]; return (time.time() - t) / reps
npar = sum(p.numel() for p in NetC(True, 1).parameters()); npar2 = sum(p.numel() for p in NetC(True, 2).parameters()); print('params width1', npar, 'width2', npar2)
WIN = 109   # windows in a 98k-sample read at stride 900
print('inference: network seconds per 98k-sample read (109 windows, batch 32, 4 threads) and DTW time (0.083 s per aligned partner, measured)')
for wd in (1, 2):
    for N in (4, 8):
        t = bench(wd, N, 32); net_s = t * WIN / 32; dtw = 0.083 * (N - 1); print(f'  width {wd}, {N-1} partners: network {net_s:.2f} s + DTW {dtw:.2f} s = {net_s + dtw:.2f} s per read -> {0.098/(net_s+dtw):.3f} M samples/s')
print('training: seconds per step, batch 48, 4 threads')
for wd in (1, 2):
    for N in (4, 8): print(f'  width {wd}, {N-1} partners: {bench(wd, N, 48, True, 2):.2f} s/step')
