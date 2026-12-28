"""Anatomical graph and temporal convolution baseline for tracked body and hands."""

import torch
from torch import nn


def topology():
    a = torch.eye(75)
    paths = [
        [0, 1, 2, 3, 7],
        [0, 4, 5, 6, 8],
        [9, 10],
        [11, 12, 14, 16, 54],
        [11, 13, 15, 33],
        [11, 23, 24, 12],
        [23, 25, 27, 29, 31],
        [24, 26, 28, 30, 32],
        [15, 17, 19, 15, 21],
        [16, 18, 20, 16, 22],
    ]
    for base in (33, 54):
        paths.append([base + i for i in [0, 5, 9, 13, 17, 0]])
        for i in [1, 5, 9, 13, 17]:
            paths.append([base, *range(base + i, base + i + 4)])
    for path in paths:
        for i, j in zip(path, path[1:]):
            a[i, j] = a[j, i] = 1.0
    return a / a.sum(1, keepdim=True)


class GraphTemporal(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.register_buffer("adjacency", topology())
        self.node = nn.Linear(6, 24)
        self.edge = nn.Linear(24, 24)
        self.project = nn.Sequential(nn.Linear(24 * 75, 128), nn.LayerNorm(128), nn.GELU())
        self.temporal = nn.Sequential(
            nn.Conv1d(128, 128, 5, padding=2),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Conv1d(128, 128, 5, dilation=2, padding=4),
            nn.BatchNorm1d(128),
        )
        self.classifier = nn.Sequential(nn.LayerNorm(128), nn.Dropout(0.25), nn.Linear(128, classes))

    def forward(self, x, return_embeddings=False):
        h = self.node(x[:, :, :75, :].clamp(-4, 4)).relu()
        g = h + self.edge(self.adjacency @ h).relu()
        p = self.project(g.flatten(2)).transpose(1, 2)
        e = (p + self.temporal(p)).mean(2)
        z = self.classifier(e)
        return (z, e) if return_embeddings else z
