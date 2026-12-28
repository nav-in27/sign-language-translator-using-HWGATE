"""Rank documented evidence separately from access and linguistic approval."""

from pathlib import Path
import json, requests, argparse


def catalog(discover=False):
    rows = json.loads(Path("configs/datasets.json").read_text(encoding="utf-8-sig"))
    if discover:
        r = requests.get(
            "https://huggingface.co/api/datasets",
            params={"search": "indian sign language", "limit": 40, "full": "true"},
            timeout=30,
        )
        r.raise_for_status()
        for item in r.json():
            url = "https://huggingface.co/datasets/" + item["id"]
            if any(a["url"] == url for a in rows):
                continue
            tags = item.get("tags", [])
            rows.append(
                dict(
                    name=item["id"],
                    url=url,
                    revision=item.get("sha"),
                    license=next((t for t in tags if t.startswith("license:")), None),
                    modalities=[t for t in tags if t.startswith("modality:")],
                    documentation=(item.get("description") or "")[:500],
                    download="Gated" if item.get("gated") else "Review",
                    task="unverified",
                    preview_allowed=False,
                )
            )
    for r in rows:
        r["quality"] = (
            sum(1 for k in ["samples", "signers", "vocabulary", "modalities", "annotation"] if r.get(k))
            * 20
        )
        r["suitability"] = (
            round(
                r["quality"] * 0.4
                + 20 * (r["task"] in ["isolated", "continuous", "fingerspelling"])
                + 20 * bool(r.get("signers", 0) or 0)
                + 20 * (r["preview_allowed"] or r["download"].startswith("Verified"))
            )
            if r["task"] != "unverified"
            else 0
        )
        r["integration"] = r.get("preprocessing") or (
            "preview" if r["preview_allowed"] else "no automatic import"
        )
    rows.sort(key=lambda r: -r["suitability"])
    Path("reports/dataset_registry.json").write_text(json.dumps(rows, indent=2))
    return [r for r in rows if r["preview_allowed"]]


def compare(root):
    candidates = []
    for d in root.iterdir():
        if not (d / "registry.json").exists():
            continue
        meta = json.loads((d / "registry.json").read_text())
        report = Path(f"reports/external_{d.name}.json")
        if not report.exists():
            continue
        rows = json.loads(report.read_text())
        known = [r for r in rows if r["known"]]
        unknown = [r for r in rows if not r["known"] and "shard2" not in r["path"]]
        if not known or not unknown:
            continue
        recall = sum(r["prediction"] == r["label"] for r in known) / len(known)
        far = sum(bool(r["prediction"]) for r in unknown) / len(unknown)
        candidates.append(
            dict(
                model=d.name,
                selection_score=meta["score"],
                cpu_p95=meta["cpu_p95_ms"],
                development_recall=recall,
                development_far=far,
                eligible=recall >= 0.85 and far <= 0.05 and meta["cpu_p95_ms"] < 30,
                validation=meta["calibration"],
                seconds=meta["seconds"],
                dataset=meta["config"]["dataset"],
                test={
                    k: v
                    for k, v in json.loads((d / "test.json").read_text()).items()
                    if k in ["top1", "top5", "macro_f1", "coverage", "n"]
                },
            )
        )
    candidates.sort(key=lambda x: -x["selection_score"])
    winner = next((c["model"] for c in candidates if c["eligible"]), None)
    Path("reports/candidates.json").write_text(
        json.dumps(dict(candidates=candidates, nomination=winner), indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--discover", action="store_true")
    p.add_argument("--compare", type=Path)
    args = p.parse_args()
    print([r["name"] for r in catalog(args.discover)])
    if args.compare:
        compare(args.compare)
