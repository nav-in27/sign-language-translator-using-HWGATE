"""Rank comparable experiments on validation only, stage a research profile atomically."""

import argparse, json, hashlib, shutil, tempfile
from pathlib import Path


def rank(root, stage=False):
    results = []
    for path in sorted(root.glob("*/registry.json")):
        d = path.parent
        if d.name == "selected" or d.name.startswith("."):
            continue
        meta = json.loads(path.read_text())
        if any(
            hashlib.sha256((d / k).read_bytes()).hexdigest() != h for k, h in meta["hashes"].items()
        ):
            raise ValueError("Artifact drift")
        val = json.loads((d / "val.json").read_text())
        if val["classes"] != meta.get("class_order", [v["gloss"] for v in meta["vocabulary"]]):
            raise ValueError("Invalid index ordering")
        eligible = (
            val["accepted"] >= 20
            and val["wrong_accepted"] / val["accepted"] <= 0.05
            and meta["cpu_p95_ms"] < 30
        )
        results.append(
            dict(
                name=d.name,
                hash=meta["hashes"]["model.onnx"],
                config=meta["config"],
                classes=len(meta["vocabulary"]),
                score=meta["score"],
                validation_top1=val["top1"],
                validation_macro_f1=val["macro_f1"],
                validation_coverage=val["coverage"],
                eligible=eligible,
                seconds=meta["seconds"],
                cpu_p95_ms=meta["cpu_p95_ms"],
                peak_gpu_bytes=meta.get("peak_gpu_bytes"),
                size=(d / "model.onnx").stat().st_size,
            )
        )
    if len({(r["config"]["dataset"], r["config"]["features"]) for r in results}) != 1:
        raise ValueError("Compare models only on the same data")
    results.sort(key=lambda r: (-r["score"], r["cpu_p95_ms"], r["size"]))
    best = next((r["name"] for r in results if r["eligible"]), None)
    for r in results:
        stats = json.loads((root / r["name"] / "test.json").read_text())
        r["test"] = {
            k: stats[k] for k in ["n", "top1", "top5", "macro_f1", "accepted", "wrong_accepted"]
        }
        r["test"]["covered_classes"] = sum(
            bool(stats["report"][c]["support"]) for c in stats["classes"]
        )
    report = dict(research_only=True, experiments=results, selected=best)
    Path("reports", root.name + "_models.json").write_text(json.dumps(report, indent=2))
    print(best, [(r["name"], round(r["score"], 4), r["eligible"]) for r in results])
    if stage and best:
        dest = root / "selected"
        src = root / best
        if dest.exists():
            if (dest / "registry.json").read_bytes() == (src / "registry.json").read_bytes():
                return
            raise ValueError("Archive the previous selection before changing profiles")
        pending = Path(tempfile.mkdtemp(prefix=".stage-", dir=root))
        for name in (
            "registry.json",
            "model.onnx",
            "best.pt",
            "prototypes.npy",
            "val.json",
            "test.json",
        ):
            shutil.copyfile(src / name, pending / name)
        pending.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--stage", action="store_true")
    args = p.parse_args()
    rank(args.root, args.stage)
