"""Static alphabet transfer diagnostic, disjoint datasets. Never used to decode continuous signing."""

import hashlib, json, time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torch import nn
import zipfile
from training.archive import read
from training.spelling import encode


def run():
    start = time.perf_counter()
    out = Path("runs/alphabet")
    out.mkdir(exist_ok=True)
    root = Path("data/isl-fs/letters")
    arrays, labels, hashes = [], [], []
    for p in sorted(root.glob("*.npz")):
        with np.load(p) as a:
            arrays.append(a["x"])
            labels.extend(a["labels"].tolist())
            hashes.extend(a["sha"].tolist())
    if (
        len(hashes) != len(set(hashes))
        or len(hashes) != json.loads(Path("reports/auxiliary.json").read_text())["realsign"]["unique"]
    ):
        raise ValueError("Incomplete extraction or duplicates")
    x = np.concatenate(arrays)
    valid = np.any(x != 0, axis=(1, 2, 3))
    x = encode(x[valid])
    labels = np.array(labels)[valid].tolist()
    classes = sorted(set(labels))
    y = torch.tensor([classes.index(g) for g in labels])
    torch.manual_seed(23)
    net = nn.Sequential(
        nn.Linear(88, 128),
        nn.LayerNorm(128),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(128, 96),
        nn.GELU(),
        nn.Linear(96, len(classes)),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    criterion = nn.CrossEntropyLoss(weight=y.bincount().float().rsqrt())
    torch.set_num_threads(2)
    for epoch in range(18):
        net.train()
        for ids in torch.randperm(len(x)).split(256):
            opt.zero_grad()
            loss = criterion(net(x[ids]), y[ids])
            loss.backward()
            opt.step()
    net.eval()
    version = hashlib.sha256("".join(hashes).encode()).hexdigest()
    torch.save(dict(weights=net.state_dict(), classes=classes, version=version), out / "final.pt")
    trials = []
    with zipfile.ZipFile("data/openhands/Indian.zip") as z, torch.inference_mode():
        for p in z.namelist():
            label = Path(p).parent.name
            if not p.endswith(".pkl") or label not in classes:
                continue
            pose = read(z.read(p))["keypoints"]
            hands = pose[:, 33:75, :2].reshape(-1, 2, 21, 2)
            zscore = net(encode(hands))
            usable = np.any(hands != 0, axis=(1, 2, 3))
            pred = classes[int(zscore[usable].mean(0).argmax())] if usable.any() else ""
            trials.append(dict(path=p, label=label, prediction=pred))
    (out / "trials.json").write_text(json.dumps(trials, indent=1))
    report = dict(
        train_source="RealSign",
        count=len(x),
        train_counts=dict(Counter(labels)),
        version=version,
        seed=23,
        device="cpu",
        epochs=18,
        seconds=time.perf_counter() - start,
        test_source="OpenHands Indian letters",
        test=len(trials),
        top1=sum(t["label"] == t["prediction"] for t in trials) / len(trials),
    )
    print(report)
    Path("reports/alphabet_transfer.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
