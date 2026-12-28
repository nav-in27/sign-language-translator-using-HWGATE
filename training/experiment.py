"""Recording-separated isolated recognition benchmark. Run as a Python module."""

import argparse, json, time
from pathlib import Path
import torch
from torch import nn
import numpy as np
import onnxruntime as ort
from training.models.ac_hwgate import ACHWGATE
from training.temporal import Temporal
from training.motion import Motion, augment
from training.metrics import evaluate, calibrate, sha


class Fusion(nn.Module):
    def __init__(self, classes, face=True):
        super().__init__()
        self.face = face
        self.parts = nn.ModuleList(
            nn.Sequential(nn.Linear(n * 6, 64), nn.LayerNorm(64), nn.GELU()) for n in (33, 21, 21, 58)
        )
        self.motion = nn.GRU(256, 64, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(128, classes))

    def forward(self, x, return_embeddings=False, continuous=False):
        streams = [
            layer(chunk.flatten(2)) for layer, chunk in zip(self.parts, x.split([33, 21, 21, 58], 2))
        ]
        if not self.face:
            streams[-1] = torch.zeros_like(streams[-1])
        h, _ = self.motion(torch.cat(streams, -1))
        if continuous:
            return self.head(h)
        e = h.mean(1)
        z = self.head(e)
        return (z, e) if return_embeddings else z


class Ensemble(nn.Module):
    """Equal-weight late fusion after independent validation calibration."""

    def __init__(self, names, root):
        super().__init__()
        self.members = nn.ModuleList([Temporal(len(names)), Motion(len(names))])
        self.sources = {}
        for key, net in zip(("tcn", "motion"), self.members):
            folder = root / key
            meta = json.loads((folder / "registry.json").read_text())
            model = folder / "best.pt"
            if (
                meta.get("class_order", [e["gloss"] for e in meta["vocabulary"]]) != names
                or meta["config"]["architecture"] != key
                or sha(model) != meta["hashes"]["best.pt"]
            ):
                raise ValueError("Parent model mismatch")
            net.load_state_dict(torch.load(model, weights_only=True, map_location="cpu"))
            self.sources[key] = dict(
                dataset=meta["config"]["dataset"],
                features=meta["config"]["features"],
                weights=sha(model),
                temperature=meta["calibration"]["temperature"],
            )

    def forward(self, x, return_embeddings=False):
        a = self.members[0](x)
        b, h = self.members[1](x, True)
        z = 0.5 * (a / self.sources["tcn"]["temperature"] + b / self.sources["motion"]["temperature"])
        # Keep motion's embedding space for the distance gate. Classifier spaces need not align.
        return (z, h) if return_embeddings else z


def run(args):
    d, out = args.data, args.out / args.model
    out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(13)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = json.loads((d / "manifest.json").read_text())
    names = sorted(set(r["label"] for r in rows))
    x = torch.from_numpy(np.load(d / "features.npy", mmap_mode="c"))
    y = torch.tensor([names.index(r["label"]) for r in rows])
    if len(x) != len(rows) or not all(torch.isfinite(chunk).all() for chunk in x.split(64)):
        raise ValueError("Invalid features or sample count mismatch")
    for key in ["recording", "sha256", "signer"]:
        seen = {}
        for r in rows:
            if not r.get(key) and key == "signer":
                continue
            if seen.setdefault(r[key], r["split"]) != r["split"]:
                raise ValueError("split overlap")
    idx = {
        s: torch.tensor([i for i, r in enumerate(rows) if r["split"] == s])
        for s in ["train", "val", "test"]
    }
    train = idx["train"]
    counts = y[train].bincount(minlength=len(names))
    assert counts.min() > 0
    if args.model == "ensemble":
        net = Ensemble(names, args.out)
        args.epochs = 0
    elif args.model == "ac":
        net = ACHWGATE(len(names))
    elif args.model == "motion":
        net = Motion(len(names))
    elif args.model == "graph":
        from training.spatial import GraphTemporal

        net = GraphTemporal(len(names))
    elif args.model == "tcn":
        net = Temporal(len(names))
    else:
        net = Fusion(len(names), args.model == "fusion")
    net = net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    loss = nn.CrossEntropyLoss(weight=counts.float().rsqrt().to(device))
    config = dict(
        hands_only=all(r.get("source") == "ISL500 hand subset" for r in rows),
        face=args.model != "no_face" and bool(x[:, :, 75:].any()),
        dataset=sha(d / "manifest.json"),
        features=sha(d / "features.npy"),
        architecture=args.model,
        epochs=args.epochs,
        batch=16,
        seed=13,
        lr=0.001,
        torch=str(torch.__version__),
        hardware=torch.cuda.get_device_name() if device == "cuda" else "cpu",
    )
    if args.model == "ensemble":
        if any(src[k] != config[k] for src in net.sources.values() for k in ("dataset", "features")):
            raise ValueError("Parent data mismatch")
        config.update(parents=net.sources, lr=None)
        torch.save(net.state_dict(), out / "best.pt")
    last = out / "last.pt"
    start, score, wait, elapsed = 0, -1, 0, 0
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=True)
        portable = lambda c: {k: v for k, v in c.items() if k not in ("hardware", "hands_only", "face")}
        if portable(ck["config"]) != portable(config):
            raise ValueError("Incompatible checkpoint")

        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        schedule.load_state_dict(ck["schedule"])
        torch.set_rng_state(ck["rng"])
        if device == "cuda" and ck["cuda"] is not None:
            torch.cuda.set_rng_state(ck["cuda"])
        start, score, wait, elapsed = ck["epoch"], ck["score"], ck["wait"], ck["elapsed"]

    @torch.no_grad()
    def infer(split):
        net.eval()
        batches = [net(x[i].to(device), True) for i in idx[split].split(16)]
        return [torch.cat(t).cpu().numpy() for t in zip(*batches)]

    begin = time.monotonic()
    for epoch in range(start, args.epochs):
        if wait >= (12 if args.model == "motion" else 7):
            break
        net.train()
        batches = list(train[torch.randperm(len(train))].split(16))
        if len(batches) > 1 and len(batches[-1]) == 1:
            batches[-2:] = [torch.cat(batches[-2:])]
        for i in batches:
            a = x[i].to(device)
            a = (
                augment(a)
                if args.model == "motion"
                else a * (1 + 0.025 * torch.randn(len(i), 1, 1, 1, device=device))
            )
            opt.zero_grad()
            loss(net(a), y[i].to(device)).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        schedule.step()
        z, _ = infer("val")
        truth = y[idx["val"]].numpy()
        val = evaluate(z, truth, names, calibrate(z, truth))
        metric = 0.8 * val["macro_f1"] + 0.2 * val["top5"]
        print(epoch, round(val["macro_f1"], 4), round(val["top1"], 4), flush=True)
        wait += 1
        if metric > score:
            score, wait = metric, 0
            torch.save(net.state_dict(), out / "best.pt")
        torch.save(
            dict(
                config=config,
                net=net.state_dict(),
                opt=opt.state_dict(),
                schedule=schedule.state_dict(),
                epoch=epoch + 1,
                score=score,
                wait=wait,
                rng=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if device == "cuda" else None,
                elapsed=elapsed + time.monotonic() - begin,
            ),
            out / "tmp.pt",
        )
        (out / "tmp.pt").replace(last)
    net.load_state_dict(torch.load(out / "best.pt", weights_only=True, map_location=device))
    # Validate export in FP32 on both execution providers, including convolution kernels.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    z, val_emb = infer("val")
    cal = calibrate(z, y[idx["val"]].numpy())
    val = evaluate(z, y[idx["val"]].numpy(), names, cal)
    if args.model == "ensemble":
        score = 0.8 * val["macro_f1"] + 0.2 * val["top5"]
    _, emb = infer("train")
    proto = np.stack([emb[y[train].numpy() == i].mean(0) for i in range(len(names))])
    np.save(out / "prototypes.npy", proto)

    def similarity(features, z):
        anchors = proto[z.argmax(1)]
        return (features * anchors).sum(1) / (
            np.linalg.norm(features, axis=1) * np.linalg.norm(anchors, axis=1) + 1e-8
        )

    correct = z.argmax(1) == y[idx["val"]].numpy()
    sim = similarity(val_emb, z)
    global_floor = max(0.35, float(np.quantile(sim[correct], 0.05))) if correct.any() else 0.35
    floors = []
    for c in range(len(names)):
        good = sim[correct & (z.argmax(1) == c)]
        floors.append(max(0.35, float(np.quantile(good, 0.05))) if len(good) >= 8 else global_floor)
    cal["prototype_min"] = floors
    val = evaluate(z, y[idx["val"]].numpy(), names, cal, sim >= np.array(floors)[z.argmax(1)])
    z, e = infer("test")
    test = evaluate(
        z, y[idx["test"]].numpy(), names, cal, similarity(e, z) >= np.array(floors)[z.argmax(1)]
    )
    for split in ("test", "val"):
        zsplit, esplit = infer(split)
        from scipy.special import softmax

        probs = softmax(zsplit / cal["temperature"], axis=1)
        rank = probs.argsort(1)[:, ::-1]
        sims = similarity(esplit, zsplit)
        with (out / (split + "_trials.jsonl")).open("w") as f:
            for j, i in enumerate(idx[split].tolist()):
                a, b = rank[j, :2]
                ok = (
                    probs[j, a] >= cal["confidence"]
                    and probs[j, a] - probs[j, b] >= cal["margin"]
                    and sims[j] >= floors[a]
                )
                print(
                    json.dumps(
                        dict(
                            file=rows[i].get("path"),
                            sha=rows[i]["sha256"],
                            label=rows[i]["label"],
                            prediction=names[a],
                            accepted=bool(ok),
                            similarity=float(sims[j]),
                            top5={names[k]: float(probs[j, k]) for k in rank[j, :5]},
                        )
                    ),
                    file=f,
                )
    for split, stats in [("test", test), ("val", val)]:
        (out / f"{split}.json").write_text(json.dumps(stats, indent=1))
    model = out / "model.onnx"
    net.cpu().eval()
    torch.set_num_threads(2)
    # Compare the exported graph to the same FP32 CPU weights, avoiding CUDA TF32.
    with torch.inference_mode():
        reference = [net(x[ids], True) for ids in idx["test"].split(8)]
        cpu_z, cpu_e = [torch.cat(t).numpy() for t in zip(*reference)]
    top_changes = int((cpu_z.argmax(1) != z.argmax(1)).sum())
    if top_changes:
        raise RuntimeError(f"CPU/GPU class mismatch on {top_changes} clips")
    torch.onnx.export(
        net,
        (x[:1], True),
        str(model),
        input_names=["input"],
        output_names=["logits", "embeddings"],
        opset_version=17,
        dynamo=False,
    )
    sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    times = []
    for j, i in enumerate(idx["test"]):
        t = time.perf_counter()
        outputs = sess.run(None, {"input": x[i : i + 1].numpy()})
        times.append((time.perf_counter() - t) * 1000)
        for expected, actual in zip((cpu_z[j], cpu_e[j]), outputs):
            np.testing.assert_allclose(expected, actual[0], atol=0.001, rtol=0.001)
    vocab = [
        dict(
            index=i,
            gloss=n,
            english=n.replace("_", " "),
            alternatives=[],
            variants=[],
            dataset=config["dataset"],
            train_count=int(counts[i]),
            metrics=test["report"][n],
            verified=False,
        )
        for i, n in enumerate(names)
    ]
    for v in vocab:
        src = next(r for r in rows if r["label"] == v["gloss"])
        v.update(
            source=src.get("source"),
            reference=src.get("reference"),
            original=src.get("original", v["gloss"]),
            validation=val["report"][v["gloss"]],
        )
    meta = dict(
        config=config,
        class_order=names,
        peak_gpu_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
        score=score,
        seconds=elapsed + time.monotonic() - begin,
        calibration=cal,
        cpu_p95_ms=float(np.percentile(times, 95)),
        vocabulary=vocab,
        hashes={p: sha(out / p) for p in ["model.onnx", "best.pt", "prototypes.npy"]},
    )
    (out / "registry.json").write_text(json.dumps(meta, indent=2))
    print(score, test["top1"], test["macro_f1"], {k: v for k, v in cal.items() if k != "prototype_min"})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model",
        choices=["ac", "fusion", "no_face", "tcn", "graph", "motion", "ensemble"],
        required=True,
    )
    p.add_argument("--epochs", type=int, default=32)
    p.add_argument("--data", type=Path, default=Path("data/holistic-v1"))
    p.add_argument("--out", type=Path, default=Path("runs/v1"))
    run(p.parse_args())
