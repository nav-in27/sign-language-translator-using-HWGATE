"""Pose and finger bone directions with paired velocities. Input remains B,T,133,6."""

import torch
from torch import nn
from training.temporal import Temporal


def augment(x):
    # Continuous time warp with endpoint jitter. Never reverse the gesture or swap hands.
    n, t = x.shape[:2]
    grid = torch.linspace(0, 1, t, device=x.device)[None]
    speed = 1 + 0.2 * torch.randn(n, 1, device=x.device).clamp(-1.5, 1.5)
    offset = 0.04 * torch.randn(n, 1, device=x.device)
    times = ((grid - 0.5) * speed + 0.5 + offset).clamp(0, 1) * (t - 1)
    ids = torch.arange(n, device=x.device)[:, None]
    low = times.long()
    pos = x[:, :, :, :2]
    p = torch.lerp(pos[ids, low], pos[ids, (low + 1).clamp_max(t - 1)], (times - low)[:, :, None, None])
    p = p * (1 + 0.04 * torch.randn(n, 1, 1, 2, device=x.device))
    vel = torch.diff(p, dim=1, prepend=p[:, 0:1])
    return torch.cat((p, vel, torch.diff(vel, dim=1, prepend=vel[:, 0:1])), -1)


class Motion(Temporal):
    def __init__(self, classes):
        super().__init__(classes)
        self.register_buffer(
            "parents",
            torch.tensor([0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]),
        )
        self.hand = nn.Sequential(nn.Linear(80, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.18))
        self.body = nn.Sequential(nn.Linear(26, 64), nn.LayerNorm(64), nn.GELU())
        self.motion = nn.Sequential(nn.Linear(28, 64), nn.LayerNorm(64), nn.GELU())
        self.fuse = nn.Sequential(nn.Conv1d(320, 128, 1), nn.BatchNorm1d(128), nn.GELU())
        self.register_buffer("anchors", torch.tensor([0, 11, 12, 13, 14, 15, 16, 19, 20, 33, 54]))
        self.register_buffer(
            "moving", torch.tensor([13, 14, 15, 16, 33, 37, 41, 45, 53, 54, 58, 62, 66, 74])
        )

    def shape(self, h):
        # Joint zero contains the torso-relative wrist, the fingers use the wrist as origin.
        points = h[:, :, 1:, :2].clamp(-4, 4)
        local = torch.cat([torch.zeros_like(points[:, :, :1]), points], dim=2)
        bones = points - local.index_select(2, self.parents)
        bones = bones / (torch.linalg.vector_norm(bones, dim=3, keepdim=True) + 0.04)
        return self.hand(torch.cat([points, bones], -1).flatten(2))

    def forward(self, x, return_embeddings=False):
        left = self.shape(x[:, :, 33:54])
        right = self.shape(x[:, :, 54:75])
        p = x.index_select(2, self.anchors)[:, :, :, :2]
        pose = self.body(torch.cat([p, p[:, :, 5:7] - p[:, :, 0:1]], 2).flatten(2).clamp(-3, 3))
        motion = self.motion(x.index_select(2, self.moving)[:, :, :, 2:4].flatten(2).clamp(-1, 1))
        z = self.fuse(torch.cat((left, right, pose, motion), 2).transpose(1, 2))
        for block in self.blocks:
            z = z + block(z)
        pooled = self.norm((z * self.weights(z).softmax(2)).sum(2) + z.mean(2))
        y = self.classifier(pooled)
        return (y, pooled) if return_embeddings else y
