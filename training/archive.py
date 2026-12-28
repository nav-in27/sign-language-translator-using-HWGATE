"""Strict reader for the pinned OpenHands pose archive. Never load arbitrary pickle globals."""

import io, pickle, struct, numpy as np
from scripts.openhands import ROOT


class PoseReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in [("numpy", "ndarray"), ("numpy", "dtype")]:
            return getattr(np, name)
        if module == "numpy.core.multiarray" and name == "_reconstruct":
            return (
                np._core.multiarray._reconstruct
                if hasattr(np, "_core")
                else np.core.multiarray._reconstruct
            )
        raise ValueError("unexpected pose object")


def read(b):
    return PoseReader(io.BytesIO(b)).load()


def inspect_prefix():
    with (ROOT / "parts/0").open("rb") as f:
        f.seek(146)
        for _ in range(45):
            hdr = f.read(30)
            if len(hdr) != 30:
                break
            h = struct.unpack("<4s5H3L2H", hdr)
            name = f.read(h[-2]).decode()
            f.read(h[-1])
            b = f.read(h[7])
            if name.endswith(".pkl") and len(b) == h[7]:
                a = read(b)
                x = a["keypoints"]
                print(
                    name,
                    a["vid_shape"],
                    x.shape,
                    x[:, :, :2].max(),
                    np.any(x[:, 33:54], axis=(1, 2)).sum(),
                    np.any(x[:, 54:], axis=(1, 2)).sum(),
                )
                if _ == 3:
                    print(
                        x[32, [0, 11, 12, 15, 16, 33, 54], :],
                        a["confidences"][32, [0, 11, 12, 15, 16, 33, 54]],
                    )
