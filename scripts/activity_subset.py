"""Verified, actor-balanced sample from KTH. Read central directory, then selected clips only."""

import io, requests, struct, zlib, time, zipfile, hashlib, json, re
from concurrent.futures import ThreadPoolExecutor
from scripts.activities import ROOT, BASE, ACTIONS


def get(url, interval):
    for i in range(4):
        try:
            with requests.get(
                url, headers={"Range": "bytes=" + interval}, stream=True, timeout=60
            ) as r:
                if r.status_code == 429:
                    raise RuntimeError("Rate limited")
                if r.status_code == 206:
                    a, b, n = map(int, re.findall(r"\d+", r.headers["Content-Range"]))
                    data = r.content
                    if len(data) == b - a + 1 and (
                        interval == f"{a}-{b}" or (interval.startswith("-") and b == n - 1)
                    ):
                        return data, n
        except requests.RequestException:
            pass
        time.sleep(2**i)
    raise IOError(url)


def download(name):
    path = ROOT / (name + ".json")
    url = BASE + name + ".zip"
    tail, n = get(url, "-65536")
    z = zipfile.ZipFile(io.BytesIO(tail))
    infos = z.infolist()
    local = ROOT / (name + ".part")

    def one(pair):
        i, info = pair
        m = re.fullmatch(r"person(\d+)_" + name + r"_d(\d)_uncomp\.avi", info.filename, re.I)
        if not m:
            return
        actor, scenario = map(int, m.groups())
        # One scenario per person per action, cycled across lighting and backgrounds.
        if scenario != 1 + (actor + ACTIONS.index(name)) % 4:
            return
        a = info.header_offset + n - len(tail)
        b = (infos[i + 1].header_offset if i + 1 < len(infos) else z.start_dir) + n - len(tail) - 1
        if local.exists() and local.stat().st_size > b:
            with local.open("rb") as f:
                f.seek(a)
                buf = f.read(b - a + 1)
        else:
            buf, _ = get(url, f"{a}-{b}")
        h = struct.unpack("<4s5H3L2H", buf[:30])
        offset = 30 + h[-1] + h[-2]
        if h[0] != b"PK\x03\x04" or buf[30 : 30 + h[-2]].decode() != info.filename:
            raise ValueError("Bad member")
        data = zlib.decompress(buf[offset : offset + info.compress_size], -15)
        if len(data) != info.file_size or zlib.crc32(data) != info.CRC or not data.startswith(b"RIFF"):
            raise ValueError("Bad video")
        digest = hashlib.sha256(data).hexdigest()
        (ROOT / (digest + ".avi")).write_bytes(data)
        return dict(
            sha256=digest,
            source=url,
            video=info.filename,
            actor=actor,
            action=name,
            condition=scenario,
            split="test" if actor <= 9 else "val" if actor <= 17 else "train",
        )

    with ThreadPoolExecutor(4) as pool:
        rows = [r for r in pool.map(one, enumerate(infos)) if r]
    path.write_text(json.dumps(rows, indent=1))
    print(name, len(rows), flush=True)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    for action in ACTIONS:
        if (ROOT / (action + ".json")).exists():
            continue
        try:
            download(action)
        except Exception as e:
            print(action, "failed", str(e)[:100], flush=True)
