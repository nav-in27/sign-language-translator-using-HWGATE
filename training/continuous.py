"""Train framewise CTC only on gloss-annotated utterances, preserving frame order."""

import argparse, json, hashlib, time
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import torch
from training.experiment import Fusion
from training.feature_extractor import feature_extractor


def decode(path, vocabulary):
    previous = 0
    spans = []
    for t, index in enumerate(path):
        if index and index != previous:
            spans.append(dict(gloss=vocabulary[index - 1], start=t, end=t + 1))
        elif index:
            spans[-1]["end"] = t + 1
        previous = index
    return spans


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + int(x != y)))
        row = new
    return row[-1]


def features(raw, aspect=None):
    if raw.ndim != 3 or raw.shape[1:] != (133, 2) or not np.isfinite(raw).all():
        raise ValueError("Expected finite T x 133 x 2")
    if aspect is not None:
        if not np.isfinite(aspect) or not 0.25 <= aspect <= 4.0:
            raise ValueError("Invalid video aspect")
        raw = raw.copy()
        visible = raw.any(axis=-1)
        # Canonicalize x:y distances to the training camera's 16:9 field.
        raw[:, :, 0] = np.where(visible, 0.5 + (raw[:, :, 0] - 0.5) * aspect * 9 / 16, 0.0)
        raw[:, 17:33] = 0
    pos = np.stack([feature_extractor.normalize_single_frame(x) for x in raw])
    return torch.from_numpy(feature_extractor.compute_motion_features(pos))[None]


def load(path, geometry=False):
    rows = json.loads(path.read_text())
    seen, splits = {}, dict(train=[], val=[], test=[])
    vocab = sorted({g for r in rows if r["split"] == "train" for g in r["glosses"]})
    for r in rows:
        s, y = r["split"], r["glosses"]
        if r.get("verified") is not True or r["language"] != "ins" or not isinstance(y, list) or not y:
            raise ValueError("Requires reviewed ordered ISL glosses")
        x = np.load(path.parent / r["file"], allow_pickle=False)
        h = hashlib.sha256(x.tobytes()).hexdigest()
        if h in seen or not r["recording"]:
            raise ValueError("Duplicate or missing recording")
        seen[h] = s
        for k in ["recording", "signer"]:
            if r.get(k) and seen.setdefault((k, r[k]), s) != s:
                raise ValueError("Group leakage")
        if len(x) < len(y) + sum(a == b for a, b in zip(y, y[1:])):
            raise ValueError("Impossible CTC alignment")
        splits[s].append(
            (
                features(x, r["shape"][0] / r["shape"][1] if geometry else None),
                torch.tensor([vocab.index(g) + 1 for g in y]),
                y,
            )
        )
    if not all(splits.values()):
        raise ValueError("Missing split")
    return splits, vocab


def train(path, out, epochs=100, alignment_weight=0.0, geometry=False):
    started = time.monotonic()
    torch.manual_seed(13)
    splits, vocab = load(path, geometry)
    out.mkdir(exist_ok=True, parents=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = Fusion(len(vocab) + 1).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    ctc = torch.nn.CTCLoss(blank=0)

    @torch.no_grad()
    def score(split, penalties):
        net.eval()
        errors = Counter()
        groups = defaultdict(list)
        total = 0
        for x, _, target in splits[split]:
            groups[x.shape[1]].append((x, target))
            total += len(target)
        for rows in groups.values():
            for i in range(0, len(rows), 32):
                batch = rows[i : i + 32]
                logits = net(torch.cat([x for x, _ in batch]).to(device), continuous=True).cpu()
                for penalty in penalties:
                    z = logits.clone()
                    z[:, :, 0] -= penalty
                    for path, (_, target) in zip(z.argmax(-1).tolist(), batch):
                        errors[penalty] += distance(target, [p["gloss"] for p in decode(path, vocab)])
        return min((errors[p] / total, p) for p in penalties)

    counts = dict(Counter(g for _, _, target in splits["train"] for g in target))
    pairs = {}
    for r in json.loads(path.read_text()):
        if r["split"] == "train" and r.get("english"):
            pairs.setdefault(" ".join(r["glosses"]), set()).add(r["english"].strip().lower())
    lexicon = {k: next(iter(v)) for k, v in pairs.items() if len(v) == 1}
    best = float("inf")
    version = hashlib.sha256(
        path.read_bytes()
        + b"ctc-b16-v3"
        + str(alignment_weight).encode()
        + (b"-aspect" if geometry else b"")
    ).hexdigest()
    resume = out / "resume.pt"
    start = 0
    elapsed = 0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["version"] != version:
            raise ValueError("Manifest changed")
        net.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if device == "cuda" and state["cuda"] is not None:
            torch.cuda.set_rng_state(state["cuda"])
        start, best, elapsed = state["epoch"], state["best"], state["elapsed"]
    for epoch in range(start, epochs):
        net.train()
        for ids in torch.randperm(len(splits["train"])).split(16):
            batch = [splits["train"][i] for i in ids]
            xs, ys, _ = zip(*batch)
            # Bucket by length so backward recurrence never sees padded frames.
            for length in sorted(set(x.shape[1] for x in xs)):
                group = [(x, y) for x, y in zip(xs, ys) if x.shape[1] == length]
                x = torch.cat([x for x, _ in group]).to(device)
                y = torch.cat([y for _, y in group]).to(device)
                opt.zero_grad()
                if alignment_weight:
                    # Perturb coordinate scale and vary missing face context in this comparison.
                    x = x * (1 + 0.04 * torch.randn(len(x), 1, 1, 1, device=device))
                    x[:, :, 75:] *= torch.rand(len(x), 1, 1, 1, device=device) > 0.2
                if geometry:
                    x[:, :, 75:] *= torch.rand(len(x), 1, 1, 1, device=device) > 0.65
                    x[:, :, :17] *= torch.rand(len(x), 1, 1, 1, device=device) > 0.3
                logits = net(x, continuous=True)
                z = logits.log_softmax(-1).transpose(0, 1)
                loss = ctc(z, y, [length] * len(group), [len(y) for _, y in group])
                if alignment_weight:
                    # Weak monotonic prior only. Real emission boundaries remain latent in CTC.
                    targets = torch.stack(
                        [tokens[torch.arange(length) * len(tokens) // length] for _, tokens in group]
                    ).to(device)
                    loss = loss + alignment_weight * torch.nn.functional.cross_entropy(
                        logits.transpose(1, 2), targets, label_smoothing=0.03
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
        current, penalty = score("val", (0.0, 1.0, 2.0, 3.0))
        if current < best:
            best = current
            torch.save(
                dict(
                    weights=net.state_dict(),
                    vocabulary=vocab,
                    epoch=epoch,
                    counts=counts,
                    penalty=penalty,
                    lexicon=lexicon,
                    geometry=geometry,
                    version=version,
                ),
                out / "ctc.pt",
            )
        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            print(epoch, best, penalty, flush=True)
            torch.save(
                dict(
                    version=version,
                    weights=net.state_dict(),
                    optimizer=opt.state_dict(),
                    epoch=epoch + 1,
                    best=best,
                    elapsed=elapsed + time.monotonic() - started,
                    rng=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state() if device == "cuda" else None,
                ),
                out / "tmp.pt",
            )
            (out / "tmp.pt").replace(resume)
    selected = torch.load(out / "ctc.pt", map_location=device, weights_only=True)
    penalty = selected["penalty"]
    net.load_state_dict(selected["weights"])
    trials = []
    net.eval()
    with torch.no_grad():
        for x, _, target in splits["test"]:
            z = net(x.to(device), continuous=True)[0]
            z[:, 0] -= penalty
            pred = decode(z.argmax(-1).tolist(), vocab)
            trials.append(dict(reference=target, hypothesis=[p["gloss"] for p in pred], spans=pred))
    report = dict(
        val_wer=best,
        test_wer=score("test", [penalty])[0],
        penalty=penalty,
        epoch=selected["epoch"],
        hardware=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        seconds=elapsed + time.monotonic() - started,
        vocabulary=vocab,
        trials=trials,
        manifest=hashlib.sha256(path.read_bytes()).hexdigest(),
        split_counts={k: len(v) for k, v in splits.items()},
    )
    report.update(
        training_gloss_counts=counts,
        lexicon_size=len(lexicon),
        batch=16,
        seed=13,
        epochs=epochs,
        alignment_weight=alignment_weight,
    )
    (out / "sequence.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--alignment-weight", type=float, default=0.0)
    args = parser.parse_args()
    train(args.manifest, args.output, alignment_weight=args.alignment_weight)
