"""Cross-source inventory and explicit mapping review. Model indices stay profile-local."""

from pathlib import Path
from collections import defaultdict, Counter
import json, re


def build(artifacts, decisions):
    rows = []
    seen = set()
    overlaps = defaultdict(list)
    for profile, metadata in artifacts.items():
        source = metadata["hashes"]["model.onnx"]
        for entry in metadata["vocabulary"]:
            key = f"{profile}/{entry['gloss']}"
            if key in seen:
                raise ValueError("Non-unique source label")
            seen.add(key)
            decision = decisions.get(key)
            if decision and (
                not all(decision.get(k) for k in ("reviewer", "canonical_id", "evidence"))
                or decision.get("source_sha") != source
            ):
                raise ValueError("Current source hash and documented linguistic review required")
            canonical = decision["canonical_id"] if decision else key
            rows.append(
                dict(
                    **entry,
                    source_id=key,
                    model_version=source,
                    canonical_id=canonical,
                    review=decision,
                )
            )
            overlaps[re.sub("[ _-]+", " ", entry["gloss"].casefold())].append(key)
    if set(decisions) - seen:
        raise ValueError("Unknown source label")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["canonical_id"]].append(row)
    if any(len(g) > 1 and not all(r["review"] for r in g) for g in grouped.values()):
        raise ValueError("Both sources require review for a merge")
    return dict(
        entries=rows,
        source_counts=dict(Counter(k.split("/")[0] for k in seen)),
        lexical_overlap={k: v for k, v in overlaps.items() if len(v) > 1},
        reviewed_meanings=sum(all(r["review"] is not None for r in g) for g in grouped.values()),
    )


if __name__ == "__main__":
    from backend.app import profiles, entries

    artifacts = {
        p: dict(vocabulary=entries[p], hashes={"model.onnx": m.loaded_artifact_sha256})
        for p, m in profiles.items()
    }
    review = Path("configs/gloss_review.json")
    result = build(artifacts, json.loads(review.read_text()) if review.exists() else {})
    Path("reports/active_vocabulary.json").write_text(json.dumps(result, indent=1))
    print(result["source_counts"], len(result["lexical_overlap"]), result["reviewed_meanings"])
