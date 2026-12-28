"""Dense + CTC fingerspelling. One signer each for fitting, calibration and test."""

import csv, json, time, hashlib
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from training.continuous import decode, distance

SOURCE = Path("data/isl-fs")
OUT = Path("runs/spelling")


def encode(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 4 or x.shape[1:] != (2, 21, 2) or not np.isfinite(x).all():
        raise ValueError("Expected two ordered hands with 21 XY landmarks each")
    wrists = x[:, :, 0, :]
    valid = np.any(x != 0, axis=(2, 3))
    centered = x - wrists[:, :, None]
    scale = np.linalg.norm(centered[:, :, [5, 9, 13, 17], :], axis=-1).mean(2).clip(0.008)
    shape = (centered / scale[:, :, None, None]).clip(-4, 4)
    relative = (wrists[:, 0] - wrists[:, 1]) / scale.mean(1)[:, None]
    relative[~valid.all(1)] = 0
    a = np.column_stack([shape.reshape(len(x), -1), relative.clip(-5, 5), valid]).astype("float32")
    return torch.tensor(a)


class Speller(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.shape = nn.Sequential(nn.Linear(88, 160), nn.LayerNorm(160), nn.GELU(), nn.Dropout(0.2))
        self.context = nn.GRU(160, 96, batch_first=True, bidirectional=True, num_layers=2, dropout=0.25)
        self.ctc = nn.Linear(192, n + 1)
        self.dense = nn.Linear(192, n + 1)

    def forward(self, x, lengths):
        h = self.shape(x)
        h = nn.utils.rnn.pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.context(h)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True)
        return self.ctc(h), self.dense(h)


def transcript(logits, vocab, penalty):
    z = logits.clone()
    z[:, 0] -= penalty
    spans = decode(z.argmax(1).tolist(), vocab)
    return "".join(s["gloss"] for s in spans), spans


def dataset():
    boundaries = defaultdict(list)
    for row in csv.DictReader((SOURCE / "letter_annotations.csv").open()):
        boundaries[row["uid"]].append((int(row["start_frame"]), int(row["end_frame"]), row["letter"]))
    splits = {"signer_00": "train", "signer_01": "val", "signer_02": "test"}
    rows = defaultdict(list)
    groups = {}
    excluded = []
    for r in csv.DictReader((SOURCE / "signer_split.csv").open()):
        uid = r["uid"]
        path = SOURCE / "hands" / (uid + ".npz")
        if not path.exists() or not boundaries[uid]:
            excluded.append(uid)
            continue
        with np.load(path) as f:
            x, sha = f["x"], str(f["sha"])
        split = splits[r["signer"]]
        source = uid.rsplit("_seg", 1)[0]
        if groups.setdefault(source, split) != split or sha in groups:
            raise ValueError("duplicate video or signer crossover")
        groups[sha] = split
        target = "".join(t for _, _, t in boundaries[uid])
        dense = [""] * len(x)
        for a, b, t in boundaries[uid]:
            for i in range((a + 3) // 4, min(len(x), (b + 3) // 4)):
                dense[i] = t
        rows[split].append((uid, encode(x), target, dense, sha))
    return rows, excluded


@torch.no_grad()
def evaluate(model, rows, vocab, device, penalties):
    model.eval()
    trials = {p: [] for p in penalties}
    for start in range(0, len(rows), 48):
        batch = rows[start : start + 48]
        lengths = torch.tensor([len(r[1]) for r in batch])
        z, _ = model(pad_sequence([r[1] for r in batch], batch_first=True).to(device), lengths)
        for logits, (uid, x, y, _, sha) in zip(z.cpu(), batch):
            for p in penalties:
                hyp, _ = transcript(logits[: len(x)], vocab, p)
                trials[p].append(
                    dict(uid=uid, sha256=sha, reference=y, hypothesis=hyp, edits=distance(y, hyp))
                )
    return {
        p: (sum(t["edits"] for t in v) / sum(len(t["reference"]) for t in v), v)
        for p, v in trials.items()
    }


def train(out=OUT, epochs=55):
    torch.manual_seed(101)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows, excluded = dataset()
    data = rows["train"]
    freq = Counter(ch for _, _, text, _, _ in data for ch in text)
    vocab = sorted(freq)
    idx = {c: i + 1 for i, c in enumerate(vocab)}
    version = hashlib.sha256(
        json.dumps([(k, uid, y, sha) for k, v in rows.items() for uid, _, y, _, sha in v]).encode()
    ).hexdigest()
    model = Speller(len(vocab)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    ctc = nn.CTCLoss(zero_infinity=True)
    weight = torch.tensor(
        [1.0] + [max(0.3, min(2.0, (150 / freq[c]) ** 0.35)) for c in vocab], device=device
    )
    dense = nn.CrossEntropyLoss(ignore_index=-1, weight=weight)
    out.mkdir(exist_ok=True, parents=True)
    best = float("inf")
    first = 0
    elapsed = 0
    start = time.monotonic()
    if (out / "last.pt").exists():
        state = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        if state["version"] != version:
            raise ValueError("Dataset changed. Use a new run directory")
        model.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        first, best, elapsed = state["epoch"] + 1, state["best"], state["seconds"]
        torch.set_rng_state(state["rng"])
        if device == "cuda" and state["cuda"] is not None:
            torch.cuda.set_rng_state(state["cuda"])
    for epoch in range(first, epochs):
        model.train()
        for group in opt.param_groups:
            group["lr"] = 0.002 * (0.3 if epoch >= 35 else 1.0)
        for ids in torch.randperm(len(data)).split(32):
            batch = [data[i] for i in ids]
            lengths = torch.tensor([len(r[1]) for r in batch])
            x = pad_sequence([r[1] for r in batch], batch_first=True).to(device)
            x = x + 0.018 * torch.randn_like(x) * (x != 0)
            target = torch.tensor([idx[c] for r in batch for c in r[2]], device=device)
            yl = torch.tensor([len(r[2]) for r in batch])
            aligned = pad_sequence(
                [torch.tensor([idx.get(c, -1) for c in r[3]]) for r in batch],
                batch_first=True,
                padding_value=-1,
            ).to(device)
            opt.zero_grad()
            logits, aux = model(x, lengths)
            loss = ctc(logits.log_softmax(-1).transpose(0, 1), target, lengths, yl) + 0.6 * dense(
                aux.transpose(1, 2), aligned
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
            opt.step()
        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            scores = evaluate(model, rows["val"], vocab, device, [-1.0, 0.0, 1.0, 2.0])
            cer, penalty = min((v[0], p) for p, v in scores.items())
            print(epoch, cer, penalty, flush=True)
            if cer < best:
                best = cer
                torch.save(
                    dict(
                        weights=model.state_dict(),
                        vocabulary=vocab,
                        counts=dict(freq),
                        penalty=penalty,
                        epoch=epoch,
                        version=version,
                    ),
                    out / "best.pt",
                )
            torch.save(
                dict(
                    weights=model.state_dict(),
                    optimizer=opt.state_dict(),
                    version=version,
                    epoch=epoch,
                    rng=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state() if device == "cuda" else None,
                    best=best,
                    seconds=elapsed + time.monotonic() - start,
                ),
                out / "next.pt",
            )
            (out / "next.pt").replace(out / "last.pt")
    ck = torch.load(out / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ck["weights"])
    cer, trials = evaluate(model, rows["test"], vocab, device, [ck["penalty"]])[ck["penalty"]]
    metrics = dict(
        test_cer=cer,
        validation_cer=best,
        epoch=ck["epoch"],
        penalty=ck["penalty"],
        version=version,
        split_counts={s: len(v) for s, v in rows.items()},
        excluded=excluded,
        characters=vocab,
        seconds=elapsed + time.monotonic() - start,
        exact=sum(t["edits"] == 0 for t in trials),
    )
    print(metrics, flush=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "trials.json").write_text(json.dumps(trials, indent=1))


if __name__ == "__main__":
    train()
