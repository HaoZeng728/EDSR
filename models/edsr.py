import torch
import torch.nn as nn

class ResBlock(nn.Module):
    def __init__(self, n_feats, res_scale=1.0):
        super(ResBlock, self).__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(n_feats, n_feats, 3, padding=1)
        )
        self.res_scale = res_scale

    def forward(self, x):
        res = self.body(x).mul(self.res_scale)
        res += x
        return res

class EDSR(nn.Module):
    def __init__(self, n_resblocks=16, n_feats=64, scale=4):
        super(EDSR, self).__init__()
        self.head = nn.Conv2d(3, n_feats, 3, padding=1)
        
        # 16个残差块
        modules_body = [ResBlock(n_feats) for _ in range(n_resblocks)]
        modules_body.append(nn.Conv2d(n_feats, n_feats, 3, padding=1))
        self.body = nn.Sequential(*modules_body)
        
        # 上采样模块 (PixelShuffle)
        self.upsample = nn.Sequential(
            nn.Conv2d(n_feats, n_feats * (scale**2), 3, padding=1),
            nn.PixelShuffle(scale)
        )
        self.tail = nn.Conv2d(n_feats, 3, 3, padding=1)

    def forward(self, x):
        # 减去均值 (可选，提升稳定性)
        x = self.head(x)
        res = self.body(x)
        res += x
        x = self.upsample(res)
        x = self.tail(x)
        return x