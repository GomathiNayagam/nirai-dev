import torch, torch.nn as nn, torch.nn.functional as F
class Student(nn.Module):
    """v4 layout at half width; same strides, frames and output size, so it drops into nirai.seeder.Seeder(net=...)"""
    def __init__(s, w=(16, 32, 48, 64, 128)):
        super().__init__(); L = []; c = 1
        for o, k in zip(w, (9, 9, 9, 9, 5)): L += [nn.Conv1d(c, o, k, 2, k // 2), nn.BatchNorm1d(o), nn.GELU()]; c = o
        s.f = nn.Sequential(*L, nn.AdaptiveAvgPool1d(8), nn.Flatten(), nn.Linear(8 * c, 64))
    def forward(s, x): return F.normalize(s.f(x), dim=1)
def embed_windows(net, x):
    """x (B, 1, samples) -> windows of 63 frames every 15 frames, pooled exactly like Seeder._embed_once; (B * windows, 64)"""
    f = net.f[:15](x); w = f.unfold(2, 63, 15); b, c, n, _ = w.shape; w = F.adaptive_avg_pool1d(w.transpose(1, 2).reshape(b * n, c, 63), 8).flatten(1); return F.normalize(net.f[17](w), dim=1)
