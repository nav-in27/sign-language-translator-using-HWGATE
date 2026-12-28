"""KTH human action negatives for local noncommercial research. Preserve original archive IDs."""

import hashlib, json, re, time, zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests

ROOT = Path("data/activities")
BASE = "https://www.csc.kth.se/cvap/actions/"
ACTIONS = ("handwaving", "handclapping", "boxing", "walking")


def fetch(action):
    target = ROOT / (action + ".zip")
    source = BASE + target.name
    tmp = target.with_suffix(".part")
    if not target.exists():
        for attempt in range(4):
            try:
                offset = tmp.stat().st_size if tmp.exists() else 0
                with requests.get(
                    source,
                    stream=True,
                    timeout=75,
                    headers={"Range": f"bytes={offset}-"} if offset else {},
                ) as r:
                    if r.status_code == 429:
                        raise ValueError("Rate limited")
                    r.raise_for_status()
                    append = r.status_code == 206 and r.headers.get("Content-Range", "").startswith(
                        f"bytes {offset}-"
                    )
                    with tmp.open("ab" if append else "wb") as f:
                        for b in r.iter_content(256 * 1024):
                            f.write(b)
                with zipfile.ZipFile(tmp) as z:
                    if z.testzip() is not None:
                        raise zipfile.BadZipFile()
                tmp.replace(target)
                break
            except (requests.RequestException, zipfile.BadZipFile) as e:
                print(action, attempt, str(e)[:180], flush=True)
                time.sleep(2**attempt)
    rows = []
    with zipfile.ZipFile(target) as z:
        for name in z.namelist():
            match = re.fullmatch(
                r"person(\d+)_" + action + r"_d(\d)_uncomp\.avi", Path(name).name, re.I
            )
            if not match:
                continue
            actor = int(match[1])
            split = (
                "test"
                if actor <= 9
                else "val"
                if actor in (10, 11, 12, 13, 14, 15, 16, 17)
                else "train"
            )
            data = z.read(name)
            if not data.startswith(b"RIFF"):
                raise ValueError("Not AVI")
            sha = hashlib.sha256(data).hexdigest()
            path = ROOT / (sha + ".avi")
            if not path.is_file():
                path.write_bytes(data)
            rows.append(
                dict(
                    sha256=sha,
                    source=source,
                    video=name,
                    actor=actor,
                    condition=match[2],
                    action=action,
                    split=split,
                )
            )
    if not rows:
        raise ValueError("No video members")
    print(action, len(rows), flush=True)
    (ROOT / (action + ".json")).write_text(json.dumps(rows, indent=1))


def collect():
    ROOT.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(2) as pool:
        jobs = {action: pool.submit(fetch, action) for action in ACTIONS}
        for name, job in jobs.items():
            try:
                job.result()
            except Exception as e:
                print(name, str(e), flush=True)


if __name__ == "__main__":
    collect()
