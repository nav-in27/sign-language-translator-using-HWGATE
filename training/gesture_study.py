"""Actor-disjoint ablations. KTH actions are out-of-vocabulary examples, never ISL glosses."""

import json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from training.metrics import calibrate, evaluate, sha

ROOT = Path("data/gesture-v1")
OUT = Path("runs/gesture-v1")
REJECT = "__activity__"
PARTS = (42, 42, 34, 126)


def inputs(x, v):
    # x: batch, time, joints, xy. Preserve missing detections instead of imputing a fist.
    def distance(i, j):
        return (x[:, :, i : i + 1] - x[:, :, j : j + 1]).norm(dim=-1, keepdim=True).clamp_min(0.01)

    def local(a, b, origin, width, valid):
        pts = ((x[:, :, a:b] - origin) / width).clamp(-3, 3)
        return (pts * valid.unsqueeze(-1)).flatten(2)

    left = local(33, 54, x[:, :, 33:34], distance(33, 42), v[:, :, 33:54])
    right = local(54, 75, x[:, :, 54:55], distance(54, 63), v[:, :, 54:75])
    centre = (x[:, :, 11:12] + x[:, :, 12:13]) / 2
    width = distance(11, 12)
    anchors = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 19, 20, 23, 24, 33, 54]
    visible = v[:, :, anchors] * (v[:, :, 11:13].amin(2, keepdim=True) > 0.4)
    body = (((x[:, :, anchors] - centre) / width).clamp(-3, 3) * visible.unsqueeze(-1)).flatten(2)
    eye = (x[:, :, 81:82] + x[:, :, 89:90]) / 2
    scale = distance(81, 89)
    face = local(75, 133, eye, scale, v[:, :, 75:])
    # Eye aperture, brow to eyelid, mouth aperture/width. Include the normalized face itself.
    gaps = [(8, 9), (16, 17), (24, 8), (29, 16), (36, 37), (32, 33), (6, 7), (14, 15), (2, 3), (0, 36)]
    expression = torch.cat(
        [((x[:, :, 75 + i : 76 + i] - x[:, :, 75 + j : 76 + j]) / scale).norm(dim=-1) for i, j in gaps],
        -1,
    )
    return torch.cat([left, right, body, face, expression.clamp_max(4)], 2)


class SensorNet(nn.Module):
    def __init__(self, classes, parts):
        super().__init__()
        self.enc = nn.ModuleList(
            nn.Sequential(nn.Linear(n, 48, bias=False), nn.LayerNorm(48), nn.GELU())
            for n in PARTS[:parts]
        )
        self.mix = nn.Sequential(
            nn.Conv1d(48 * parts, 96, 3, padding=1),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.Dropout(0.22),
            nn.Conv1d(96, 96, 5, padding=2),
            nn.BatchNorm1d(96),
            nn.GELU(),
        )
        self.out = nn.Sequential(nn.Dropout(0.3), nn.Linear(96 * 3, classes))

    def forward(self, x):
        features = torch.cat([m(a) for m, a in zip(self.enc, x.split(PARTS, -1))], 2)
        h = self.mix(features.transpose(1, 2))
        return self.out(nn.functional.adaptive_avg_pool1d(h, 3).flatten(1))


def study():
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = json.loads((ROOT / "manifest.json").read_text())
    if len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Duplicate recording")
    owners = {}
    data = []
    for r in rows:
        if owners.setdefault(r["signer"], r["split"]) != r["split"]:
            raise ValueError("Signer overlap")
        with np.load(ROOT / (r["sha256"] + ".npz")) as raw:
            if str(raw["sha"]) != r["sha256"]:
                raise ValueError("Identity mismatch")
            if data and face != raw["face"].tolist():
                raise ValueError("Landmark order mismatch")
            face = raw["face"].tolist()
            data.append((raw["x"], raw["visibility"]))
    x = inputs(*(torch.tensor(np.stack(a)) for a in zip(*data))).to(device)
    if not x.isfinite().all():
        raise ValueError("Invalid features")
    names = sorted(set(r["label"] for r in rows) - {REJECT})
    y = torch.tensor(
        [names.index(r["label"]) if r["label"] in names else len(names) for r in rows], device=device
    )
    idx = {
        s: torch.tensor([i for i, r in enumerate(rows) if r["split"] == s], device=device)
        for s in ("train", "val", "test")
    }
    if any(not (y[a] == len(names)).any() for a in idx.values()):
        raise ValueError("Incomplete negative data")
    OUT.mkdir(parents=True, exist_ok=True)
    report = dict(
        manifest=sha(ROOT / "manifest.json"),
        seed=13,
        face_indices=face,
        device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        torch=str(torch.__version__),
        epochs=50,
        batch=32,
        lr=0.002,
        actors=owners,
        experiments={},
    )
    for name, parts, neg in [
        ("hands", 2, False),
        ("hands_body", 3, False),
        ("hands_body_face", 4, False),
        ("hands_body_face_negative", 4, True),
    ]:
        start = time.perf_counter()
        torch.manual_seed(13)
        classes = names + ([REJECT] if neg else [])
        model = SensorNet(len(classes), parts).to(device)
        train = idx["train"]
        train = train[y[train] < len(classes)]
        opt = torch.optim.AdamW(model.parameters(), lr=0.002)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 50)
        loss = nn.CrossEntropyLoss(weight=y[train].bincount().float().rsqrt())
        best = -1.0
        for epoch in range(50):
            model.train()
            for b in train[torch.randperm(len(train), device=device)].split(32):
                a = x[b]
                t = torch.linspace(-1, 1, a.shape[1], device=device)[None, :]
                t = t * (0.8 + 0.4 * torch.rand(len(b), 1, device=device)) + 0.05 * torch.randn(
                    len(b), 1, device=device
                )
                a = a[
                    torch.arange(len(b), device=device)[:, None],
                    ((t.clamp(-1, 1) + 1) * 0.5 * (a.shape[1] - 1)).round().long(),
                ]
                a = a * (1 + 0.045 * torch.randn(len(a), 1, 1, device=device))
                opt.zero_grad()
                loss(model(a), y[b]).backward()
                opt.step()
            sched.step()
            model.eval()
            with torch.inference_mode():
                b = idx["val"]
                correct = model(x[b]).argmax(1) == y[b]
                signed = y[b] < len(names)
                score = float(correct[signed].float().mean())
                if neg:
                    score = 0.8 * score + 0.2 * float(correct[~signed].float().mean())
                if score > best:
                    best, at = score, epoch + 1
                    torch.save(model.state_dict(), OUT / (name + ".pt"))
        model.load_state_dict(torch.load(OUT / (name + ".pt"), weights_only=True))
        result = dict(
            best_epoch=at,
            parts=parts,
            seconds=time.perf_counter() - start,
            train=len(train),
            checkpoint=sha(OUT / (name + ".pt")),
            classes=classes,
        )
        for split in ("val", "test"):
            b = idx[split]
            with torch.inference_mode():
                z = model(x[b]).cpu().numpy()
            truth = y[b].cpu().numpy()
            signed = truth < len(names)
            if split == "val":
                cal = calibrate(z[signed], truth[signed])
                result["calibration"] = cal
            stat = evaluate(z[signed], truth[signed], classes, cal)
            stat["macro_f1"] = sum(stat["report"][n]["f1-score"] for n in names) / len(names)
            scores = torch.tensor(z / cal["temperature"]).softmax(1)
            prob, index = scores.topk(2, dim=1)
            accepted = (
                (index[:, 0] < len(names))
                & (prob[:, 0] >= cal["confidence"])
                & (prob[:, 0] - prob[:, 1] >= cal["margin"])
            ).numpy()
            stat.update(
                accepted=int(accepted[signed].sum()),
                wrong_accepted=int(((z.argmax(1) != truth) & signed & accepted).sum()),
                coverage=float(accepted[signed].mean()),
                negative_count=int((~signed).sum()),
                false_accepts=int(accepted[~signed].sum()),
                raw_negative_as_sign=int((z[~signed].argmax(1) < len(names)).sum()),
            )
            trials = [
                dict(
                    sha256=rows[i]["sha256"],
                    reference=rows[i]["label"],
                    activity=rows[i].get("action"),
                    predicted=classes[j],
                    accepted=bool(k),
                    probability=float(p),
                )
                for i, j, k, p in zip(b.tolist(), z.argmax(1), accepted, prob[:, 0])
            ]
            (OUT / f"{name}-{split}.json").write_text(
                json.dumps(dict(metrics=stat, trials=trials), indent=1)
            )
            result[split] = {
                k: a for k, a in stat.items() if k not in ("report", "confusion", "classes")
            }
        report["experiments"][name] = result
        print(name, result["test"], flush=True)
    Path("reports/gesture_study.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    study()
