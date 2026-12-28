"""Shared landmark TCN with explicit hand, head/arm, velocity and location paths."""

import torch
from torch import nn


class Temporal(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.hand = nn.Sequential(nn.Linear(40, 80), nn.LayerNorm(80), nn.GELU(), nn.Dropout(0.15))
        self.body = nn.Sequential(nn.Linear(38, 48), nn.LayerNorm(48), nn.GELU())
        self.motion = nn.Sequential(nn.Linear(96, 48), nn.LayerNorm(48), nn.GELU())
        self.fuse = nn.Sequential(nn.Conv1d(256, 128, 1), nn.BatchNorm1d(128), nn.GELU())
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(128, 128, 5, padding=2 * d, dilation=d, groups=128),
                    nn.BatchNorm1d(128),
                    nn.GELU(),
                    nn.Conv1d(128, 128, 1),
                    nn.Dropout(0.18),
                )
                for d in (1, 2, 4)
            ]
        )
        self.weights = nn.Conv1d(128, 1, 1)
        self.norm = nn.LayerNorm(128)
        self.classifier = nn.Sequential(nn.Dropout(0.22), nn.Linear(128, classes))

    def forward(self, x, return_embeddings=False):
        left = self.hand(x[:, :, 34:54, :2].flatten(2).clamp(-4, 4))
        right = self.hand(x[:, :, 55:75, :2].flatten(2).clamp(-4, 4))
        body = torch.cat([x[:, :, :17, :2], x[:, :, 33:34, :2], x[:, :, 54:55, :2]], 2)
        pose = self.body(body.flatten(2).clamp(-4, 4))
        motion = self.motion(
            torch.cat([x[:, :, 11:17, 2:4], x[:, :, 33:75, 2:4]], 2).flatten(2).clamp(-1, 1)
        )
        z = self.fuse(torch.cat([left, right, pose, motion], 2).transpose(1, 2))
        for block in self.blocks:
            z = z + block(z)
        pooled = self.norm((z * self.weights(z).softmax(2)).sum(2) + z.mean(2))
        y = self.classifier(pooled)
        return (y, pooled) if return_embeddings else y
