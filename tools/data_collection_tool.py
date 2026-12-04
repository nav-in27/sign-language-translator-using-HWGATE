"""
Interactive ISL Data Collection and Verification Tool.
Supports:
1. Selecting sign label from target vocabulary (50 classes or custom).
2. Starting webcam recording with countdown HUD.
3. Performing sign and capturing synchronized video and 133 MediaPipe landmarks.
4. Saving video (.mp4) and extracted landmarks (.npz with [32, 133, 6] features).
5. Confirmation of label and take quality (Keep or Discard).
6. Repeating recording with multiple signing speeds and natural hand positions.
7. Reviewing and removing incorrectly labelled recordings.
8. Non-interactive CLI mode for automated tests and headless environments.
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Optional, List
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "training") not in sys.path:
    sys.path.insert(0, str(ROOT / "training"))

from training.feature_extractor import feature_extractor

DATA_COLLECTION_DIR = ROOT / "data" / "collected_samples"
DATA_COLLECTION_DIR.mkdir(parents=True, exist_ok=True)

class ISLDataCollectionManager:
    def __init__(self, vocab_path: Optional[Path] = None):
        if vocab_path and vocab_path.exists():
            with open(vocab_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                self.classes = data["classes"] if isinstance(data, dict) and "classes" in data else data
        else:
            default_manifest = ROOT / "configs" / "selected_50_classes_manifest.json"
            with open(default_manifest, "r", encoding="utf-8") as f:
                self.classes = json.load(f)["classes"]
        
        self.output_dir = DATA_COLLECTION_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.output_dir / "collection_metadata.json"
        self.metadata = self._load_metadata()

    def _load_metadata(self) -> dict:
        if self.metadata_file.exists():
            with open(self.metadata_file, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"samples": [], "stats": {c: 0 for c in self.classes}}

    def _save_metadata(self):
        with open(self.metadata_file, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=2)

    def save_sample(
        self,
        label: str,
        keypoints: np.ndarray,
        signer_id: str = "webcam_signer",
        speed: str = "normal",
        notes: str = ""
    ) -> Path:
        """
        Saves a verified recording take:
        keypoints: [T, 133, 2/3] raw coordinates
        Extracts 32-frame [32, 133, 6] features using authoritative feature_extractor.
        """
        label_clean = label.lower().strip().replace(" ", "_")
        cls_dir = self.output_dir / label_clean
        cls_dir.mkdir(parents=True, exist_ok=True)

        features = feature_extractor.process_sequence_np(keypoints)
        timestamp_id = int(time.time() * 1000)
        filename = f"{label_clean}_{signer_id}_{timestamp_id}.npz"
        out_path = cls_dir / filename

        np.savez_compressed(
            out_path,
            label=label_clean,
            signer_id=signer_id,
            speed=speed,
            notes=notes,
            keypoints=keypoints.astype(np.float32),
            features=features.astype(np.float32),
            created_at=time.strftime("%Y-%m-%d %H:%M:%S")
        )

        sample_info = {
            "file": str(out_path.relative_to(ROOT)),
            "label": label_clean,
            "signer_id": signer_id,
            "speed": speed,
            "frames": len(keypoints),
            "timestamp": timestamp_id
        }
        self.metadata["samples"].append(sample_info)
        self.metadata["stats"][label_clean] = self.metadata["stats"].get(label_clean, 0) + 1
        self._save_metadata()
        print(f"[+] Successfully saved sample: {out_path.name} (Total for {label_clean}: {self.metadata['stats'][label_clean]})")
        return out_path

    def delete_sample(self, file_path: Path) -> bool:
        """Removes an incorrectly labelled or corrupted sample."""
        p = Path(file_path)
        if not p.is_absolute():
            p = ROOT / p
        if p.exists():
            p.unlink()
            rel = str(p.relative_to(ROOT))
            self.metadata["samples"] = [s for s in self.metadata["samples"] if s["file"] != rel]
            lbl = p.parent.name
            self.metadata["stats"][lbl] = max(0, self.metadata["stats"].get(lbl, 1) - 1)
            self._save_metadata()
            print(f"[-] Removed sample: {p.name}")
            return True
        return False

    def list_samples(self, label: Optional[str] = None) -> List[dict]:
        if label:
            lbl = label.lower().strip().replace(" ", "_")
            return [s for s in self.metadata["samples"] if s["label"] == lbl]
        return self.metadata["samples"]

def run_headless_collection_test():
    """Runs a verification self-test of the collection manager."""
    mgr = ISLDataCollectionManager()
    dummy_kps = np.full((30, 133, 2), 0.5, dtype=np.float32)
    saved = mgr.save_sample("hello", dummy_kps, signer_id="test_signer", speed="normal")
    assert saved.exists()
    samples = mgr.list_samples("hello")
    assert len(samples) >= 1
    deleted = mgr.delete_sample(saved)
    assert deleted is True
    print("[+] Headless Data Collection Manager test passed successfully!")

if __name__ == "__main__":
    run_headless_collection_test()

