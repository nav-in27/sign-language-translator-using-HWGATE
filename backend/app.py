from fastapi import HTTPException, FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Union, Optional
import uvicorn
import subprocess
import os
import sys
import json
import time
import uuid
from pathlib import Path
from collections import Counter
import hashlib
from datetime import datetime, timezone

backend_dir = os.path.dirname(os.path.abspath(__file__))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

sys.path.insert(0, os.path.dirname(backend_dir))
from backend.inference import isl_model
from backend.translator import nmt_engine
from catalog import ROOT, SpellService, checkpoint_vocab, catalog

profiles = {"default": isl_model}
for key, folder in (("extended", "runs/include/selected"), ("signers", "runs/signers/tcn")):
    config_path = ROOT / folder / "registry.json"
    if config_path.exists():
        profiles[key] = type(isl_model)(bundle=str(config_path.parent))
entries = {key: catalog(model) for key, model in profiles.items()}
# Release the verified ensemble only on explicit whole-sign boundaries. Streaming
# continues to use its independently evaluated model and event calibration.
clip_overrides = {}
clip_release = ROOT / "configs/include_clip.json"
if clip_release.is_file() and "extended" in profiles:
    release = json.loads(clip_release.read_text())
    bundle = ROOT / "runs/include/ensemble"
    if (bundle / "registry.json").is_file():
        if hashlib.sha256((bundle/"registry.json").read_bytes()).hexdigest()!=release["registry"]:
            raise ValueError("Unreviewed whole-sign bundle")
        candidate = type(isl_model)(bundle=str(bundle))
        if candidate.loaded_artifact_sha256!=release["model"] or candidate.label_map!=profiles["extended"].label_map:
            raise ValueError("Whole-sign vocabulary or model mismatch")
        clip_overrides["extended"]=candidate
clip_entries={k:catalog(model) for k,model in clip_overrides.items()}
spell_path = Path(os.environ.get("ISL_SPELL", str(ROOT / "runs/spelling/best.pt")))
speller = (
    SpellService(spell_path)
    if spell_path.is_file() and spell_path.with_name("metrics.json").exists()
    else None
)
if speller:
    entries["spelling"] = speller.entries
sequence_model = None
ctc_path = os.getenv("ISL_CTC")
if ctc_path is None:
    ctc_path = next(
        (
            str(p / "ctc.pt")
            for p in [
                ROOT / "runs" / name
                for name in ("sequence-v5", "sequence-v4", "sequence-v3", "sequence-v2")
            ]
            if (p / "ctc.pt").is_file() and (p / "sequence.json").is_file()
        ),
        None,
    )
if ctc_path:
    import torch
    import numpy as np
    from training.continuous import decode
    from training.decoder_audit import make_network, forward

    torch.set_num_threads(int(os.getenv("ISL_INFERENCE_THREADS", "2")))
    ctc_hash = hashlib.sha256(Path(ctc_path).read_bytes()).hexdigest()
    audited = ROOT / "reports/decoder_audit.json"
    if Path(ctc_path).resolve() == (ROOT / "runs/sequence-v5/ctc.pt").resolve() and audited.is_file():
        if json.loads(audited.read_text())["sha256"] != ctc_hash:
            raise RuntimeError("Sequence checkpoint differs from the evaluated artifact")
    checkpoint = torch.load(ctc_path, map_location="cpu", weights_only=True)
    sequence_vocab = checkpoint["vocabulary"]
    sequence_model = make_network(checkpoint)
    counts = checkpoint.get("counts", {})
    entries["continuous"] = checkpoint_vocab(
        sequence_vocab,
        counts,
        "ISL-CSLTR",
        "https://www.kaggle.com/datasets/drblack00/isl-csltr-indian-sign-language-dataset",
    )

app = FastAPI(title="ISL Translator Edge API")

# Allow CORS for local React development
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ISL_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


class KeypointData(BaseModel):
    keypoints: List[List[float]]
    confidences: Union[List[List[float]], List[float]]
    profile: str = "default"
    mode: Optional[str] = "sentence"
    seq_id: Optional[int] = 0
    timestamp: Optional[float] = 0.0
    trace_id: Optional[str] = None
    session_id: Optional[str] = None


# Session state for tracking gloss buffer and real-time translation
session_state: Dict[str, Any] = {
    "gloss_buffer": [],
    "last_sign_time": 0.0,
    "last_translated": "",
    "last_gloss": "",
    "last_event_id": None,
}


def reset_live_session() -> None:
    """Start a fresh browser stream without inheriting stale sequence state."""
    isl_model.reset()
    session_state["gloss_buffer"] = []
    session_state["last_gloss"] = ""
    session_state["last_translated"] = ""
    session_state["last_sign_time"] = 0.0
    session_state["last_event_id"] = None


from collections import OrderedDict
from threading import Lock
from starlette.concurrency import run_in_threadpool
from review import draft, translate_reviewed
from events import EventTracker
from pydantic import ValidationError
import math


class Stream:
    def __init__(self, model=None, state=None):
        self.model = model or isl_model.new_stream()
        self.state = state if state is not None else {}
        self.lock = Lock()
        self.policy = os.getenv("ISL_POLICY", "event")
        self.tracker = EventTracker(self.model)
        self.profile = "default"

    def process(self, frame):
        with self.lock:
            return self._process(frame)

    def _process(self, frame):
        start = time.perf_counter()
        if frame.profile not in profiles:
            return {"state": "ERROR", "error": "Requested model is unavailable"}
        if frame.profile != self.profile:
            self.profile = frame.profile
            self.model = profiles[frame.profile].new_stream()
            self.tracker = EventTracker(self.model)
            self.state.clear()
        model, state = self.model, self.state
        mode = frame.mode or "sentence"
        if mode not in ("isolated", "sentence"):
            return {"state": "ERROR", "error": "Continuous checkpoint unavailable"}
        if (
            len(frame.keypoints) != 133
            or len(frame.confidences) != 133
            or len({len(v) for v in frame.keypoints}) != 1
            or any(len(v) not in (2, 3) or not all(map(math.isfinite, v)) for v in frame.keypoints)
            or any(
                (len(c) != 1 or not 0 <= c[0] <= 1) if isinstance(c, list) else not 0 <= c <= 1
                for c in frame.confidences
            )
            or not math.isfinite(frame.timestamp or 0)
        ):
            return {"state": "ERROR", "error": "Expected 133 finite landmarks and confidence values"}
        if (
            state.get("mode") != mode
            or state.get("id") != frame.session_id
            or (not frame.session_id and frame.seq_id == 1 and model.last_processed_seq_id > 1)
        ):
            model.reset()
            self.tracker.clear()
            state.clear()
            state.update(mode=mode, id=frame.session_id, gloss_buffer=[])
        result = (
            self.tracker.step(frame)
            if self.policy == "event"
            else model.predict(
                frame.keypoints,
                frame.confidences,
                seq_id=frame.seq_id or 0,
                timestamp=frame.timestamp or 0.0,
                session_id=frame.session_id,
            )
        )
        decoded = time.perf_counter()
        buf = state["gloss_buffer"]
        if (
            result.state == "CONFIRMED"
            and not result.is_unknown
            and result.confirmed_sign
            and result.event_id
        ):
            if result.event_id != state.get("last_event_id"):
                if mode == "isolated":
                    buf.clear()
                buf.append(result.confirmed_sign)
                state["last_event_id"] = result.event_id
                state["last_translated"] = draft(buf)
        payload = result.to_dict()
        payload["translation"] = state.get("last_translated", "") if result.confirmed_sign else ""
        payload.update(
            profile=frame.profile,
            trace_id=frame.trace_id or str(uuid.uuid4()),
            live_diagnostics=model.get_live_diagnostics(),
            raw_glosses=" ".join(buf),
            sentence_translation=state.get("last_translated", ""),
            translation_confidence=None,
            review_required=bool(buf),
            speech_action="none",
            engine=model.engine_type,
            model_version=model.loaded_artifact_sha256,
            recognition_ms=round((decoded - start) * 1000, 3),
            translation_ms=round((time.perf_counter() - decoded) * 1000, 3),
        )
        return payload


@app.websocket("/ws/predict")
async def websocket_predict(websocket: WebSocket):
    origin = websocket.headers.get("origin")
    if origin and origin not in os.getenv(
        "ISL_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(","):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    stream = Stream()
    try:
        while True:
            try:
                data = await websocket.receive_json()
                if data.get("reset") is True:
                    stream = Stream()
                    continue
                frame = KeypointData(**data)
                payload = await run_in_threadpool(stream.process, frame)
            except (ValidationError, ValueError, TypeError, AttributeError):
                payload = {"state": "ERROR", "error": "Invalid frame"}
            await websocket.send_json(payload)
    except WebSocketDisconnect:
        return


http_streams = OrderedDict()
legacy = Stream(isl_model, session_state)


@app.post("/predict")
async def predict_gesture(data: KeypointData):
    stream = legacy
    if data.session_id:
        stream = http_streams.pop(data.session_id, None) or Stream()
        http_streams[data.session_id] = stream
        if len(http_streams) > 64:
            http_streams.popitem(last=False)
    return await run_in_threadpool(stream.process, data)


@app.get("/pipeline/trace")
def get_pipeline_trace():
    """Returns recent stage-by-stage event log for complete pipeline trace."""
    return {"count": len(isl_model.event_log), "events": isl_model.get_latest_event_trace()}


@app.post("/reload_model")
async def reload_model():
    if os.getenv("ISL_LOCAL_ADMIN") != "1":
        raise HTTPException(403, "Local administration is disabled")
    try:
        isl_model.load_model()
        http_streams.clear()
        return {"status": "success", "engine": isl_model.engine_type, "classes": isl_model.num_classes}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.get("/model/status")
def model_status():
    return {
        **isl_model.get_model_status(),
        "continuous_available": sequence_model is not None,
        "spelling_available": speller is not None,
        "sequence_version": ctc_hash if sequence_model is not None else None,
        "sequence_validation": checkpoint.get("validation") if sequence_model is not None else None,
        "profiles": {
            key: dict(
                engine=model.engine_type, count=model.num_classes, version=model.loaded_artifact_sha256
            )
            for key, model in profiles.items()
        },
        "catalog": entries,
        "clip_catalog": clip_entries,
        "clip_overrides": {k:dict(engine=m.engine_type,version=m.loaded_artifact_sha256,count=m.num_classes)
                          for k,m in clip_overrides.items()},
        "sequence_vocabulary": sequence_vocab if sequence_model is not None else [],
    }


class Utterance(BaseModel):
    frames: List[List[List[float]]]
    timestamps: Optional[List[float]] = None
    aspect: float = 16 / 9


class IsolatedClip(Utterance):
    profile: str = "default"


@app.post("/isolated")
def isolated_clip(data: IsolatedClip):
    from training.feature_extractor import feature_extractor
    import numpy as np

    if data.profile not in profiles:
        return {"error": "Unknown recognition profile"}
    start = time.perf_counter()
    model = clip_overrides.get(data.profile,profiles[data.profile])
    reject = dict(
        state="UNCERTAIN", translation="", glosses="", speech_action="none", translation_confidence=None
    )
    try:
        x = np.asarray(data.frames, dtype=np.float32)
        if not 8 <= len(x) <= 300 or x.shape[1:] != (133, 2) or not np.isfinite(x).all():
            return reject
        if data.timestamps is not None:
            times = np.asarray(data.timestamps)
            if (
                len(times) != len(x)
                or not np.isfinite(times).all()
                or np.any(np.diff(times) <= 0)
                or np.any(np.diff(times) > 1.0)
            ):
                return reject
    except ValueError:
        return reject
    for j in (33, 54):
        bad = np.linalg.norm(x[:, j + 9] - x[:, j], axis=1) < 0.008
        x[bad, j : j + 21] = 0
    visible = np.any(x[:, 33:75] != 0, axis=(1, 2))
    if visible.sum() < 8 or visible.mean() < 0.35:
        return reject
    ids = np.flatnonzero(visible)
    x = x[ids[0] : ids[-1] + 1]
    if np.median(np.linalg.norm(x[:, 11] - x[:, 12], axis=1)) < 0.05:
        return reject
    if getattr(model, "hands_only", False):
        x[:, :33] = 0
    if not getattr(model, "wants_face", True):
        x[:, 75:] = 0
    hands = x[:, 33:75].reshape(len(x), 2, 21, 2)
    valid = hands.any((2, 3))
    motion = np.abs(np.diff(hands, axis=0)).mean((2, 3))[valid[1:] & valid[:-1]]
    if len(motion) < 5 or np.median(motion) < 0.0006:
        return reject
    first = model.predict_sequence_features(feature_extractor.process_sequence_np(x))
    second = model.predict_sequence_features(feature_extractor.process_sequence_np(x[::2]))
    result = dict(
        reject,
        top_predictions=first.top_predictions,
        model_version=model.loaded_artifact_sha256,
        recognition_ms=(time.perf_counter() - start) * 1000,
    )
    if first.is_unknown or second.is_unknown or first.label != second.label:
        return result
    return dict(
        result,
        state="REVIEW",
        glosses=first.label,
        confidence=first.confidence,
        translation=draft([first.label]),
    )


class Spelling(Utterance):
    timestamps: List[float]


@app.post("/spell")
def spell(data: Spelling):
    start = time.perf_counter()
    if speller is None:
        return {"error": "Fingerspelling model unavailable"}
    try:
        result = speller.predict(data.frames, data.timestamps)
        return dict(result, recognition_ms=(time.perf_counter() - start) * 1000)
    except ValueError as err:
        return {"error": str(err)}


@app.post("/sequence")
def predict_utterance(data: Utterance):
    start = time.perf_counter()
    if sequence_model is None:
        return {"error": "No continuous checkpoint configured"}
    try:
        if data.timestamps is not None:
            times = np.asarray(data.timestamps)
            if (
                len(times) != len(data.frames)
                or not np.isfinite(times).all()
                or np.any(np.diff(times) <= 0)
                or np.any(np.diff(times) > 1.0)
            ):
                raise ValueError("Dropped or stale frames")
        raw = np.asarray(data.frames, dtype=np.float32)
        if not 10 <= len(raw) <= 300 or raw.shape[1:] != (133, 2) or not np.isfinite(raw).all():
            raise ValueError
    except ValueError:
        return {"error": "Capture 10 to 300 ordered frames of one utterance"}
    if np.any(raw[:, 33:75], axis=(1, 2)).sum() < 4:
        return {
            "state": "UNCERTAIN",
            "glosses": "",
            "spans": [],
            "translation": "",
            "speech_action": "none",
        }
    indices = np.linspace(0, len(raw) - 1, min(20, len(raw)), dtype=int)
    if data.timestamps is not None and len(raw) > 20:
        grid = np.linspace(times[0], times[-1], 20)
        indices = np.abs(times[:, None] - grid).argmin(0)
        if len(np.unique(indices)) < 16:
            return {
                "state": "UNCERTAIN",
                "glosses": "",
                "spans": [],
                "translation": "",
                "speech_action": "none",
            }
    if not 0.25 <= data.aspect <= 4.0:
        return {"error": "Invalid frame aspect ratio"}
    sample = raw[indices]
    if (
        np.median(np.linalg.norm(sample[:, 11] - sample[:, 12], axis=1)) < 0.05
        or np.max(np.std(sample[:, 13:17], axis=0)) < 0.002
    ):
        return {
            "state": "UNCERTAIN",
            "glosses": "",
            "spans": [],
            "translation": "",
            "speech_action": "none",
        }
    if checkpoint.get("architecture") == "trajectory-aligned" and len(sample) < 20:
        return {"error": "Record at least 20 tracked frames for alignment."}
    with torch.inference_mode():
        logits = forward(sample, data.aspect, sequence_model, checkpoint)
        logits[:, 0] -= checkpoint.get("penalty", 0.0)
        p = logits.softmax(-1)
        decoding = time.perf_counter()
        spans = decode(p.argmax(-1).tolist(), sequence_vocab)
    for span in spans:
        span["peak"] = float(p[span["start"] : span["end"]].amax())
        span["start_frame"] = int(indices[span["start"]])
        span["last_frame"] = int(indices[span["end"] - 1])
    gloss = " ".join(s["gloss"] for s in spans)
    return {
        "state": "UNCERTAIN",
        "glosses": gloss,
        "spans": spans,
        "model_version": ctc_hash,
        "review_required": True,
        "recognition_confidence": None,
        "recognition_ms": (decoding - start) * 1000,
        "decoding_ms": (time.perf_counter() - decoding) * 1000,
        "translation": "",
        "translation_confidence": None,
        "speech_action": "none",
        "experimental": True,
    }


class ReviewedGlosses(BaseModel):
    glosses: str


@app.post("/sequence/review")
def sequence_review(data: ReviewedGlosses):
    if sequence_model is None:
        return {"error": "Sequence model unavailable"}
    gloss = " ".join(data.glosses.upper().split())
    text = translate_reviewed(gloss, checkpoint.get("lexicon", {}))
    return {
        "state": "REVIEW" if text else "UNCERTAIN",
        "glosses": gloss,
        "translation": text,
        "translation_confidence": None,
        "speech_action": "none",
        "experimental": True,
    }


@app.get("/evaluation/summary")
def evaluation_summary():
    if os.getenv("ISL_BUNDLE"):
        with open(os.path.join(os.environ["ISL_BUNDLE"], "test.json")) as f:
            return {"status": "research_only", "metrics": json.load(f)}
    root_reports = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
    report_path = os.path.join(root_reports, isl_model.profile["report"])
    if not os.path.exists(report_path):
        report_path = os.path.join(root_reports, "clean_unweighted_aug_lr5e4_test_final.json")
    if not os.path.exists(report_path):
        return {"status": "not_evaluated", "message": "No current evaluation report is available."}
    with open(report_path, "r", encoding="utf-8") as handle:
        report = json.load(handle)
    checkpoint_path = report.get("checkpoint")
    if checkpoint_path and not os.path.isabs(checkpoint_path):
        checkpoint_path = os.path.abspath(
            os.path.join(os.path.dirname(os.path.dirname(report_path)), checkpoint_path)
        )

    def file_hash(path):
        if not path or not os.path.exists(path):
            return None
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    current = isl_model.get_model_status()
    report["status"] = (
        "current_checkpoint"
        if current.get("checkpoint_sha256") and file_hash(checkpoint_path) == current["checkpoint_sha256"]
        else "historical_checkpoint"
    )
    report["report_checkpoint_path"] = checkpoint_path
    report["report_checkpoint_sha256"] = file_hash(checkpoint_path)
    report["current_checkpoint_sha256"] = current.get("checkpoint_sha256")
    report["evaluation_report_path"] = os.path.abspath(report_path)
    report["report_mtime_utc"] = datetime.fromtimestamp(
        os.path.getmtime(report_path), timezone.utc
    ).isoformat()
    return report


class TranslateRequest(BaseModel):
    text: str


@app.post("/reset")
async def api_reset():
    reset_live_session()
    return {"status": "success", "message": "Live session and sentence buffer reset"}


@app.post("/translate")
async def translate_text(req: TranslateRequest):
    words = req.text.lower().split()
    result = draft(words) if all(w in isl_model.label_map for w in words) else ""
    return {
        "input": req.text,
        "translation": result,
        "review_required": True,
        "translation_confidence": None,
    }


@app.post("/benchmark/run")
async def run_benchmark():
    if os.getenv("ISL_LOCAL_ADMIN") != "1":
        raise HTTPException(403, "Local administration is disabled")
    training_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "training")
    status_path = os.path.join(training_dir, "benchmark_status.json")
    with open(status_path, "w") as f:
        json.dump({"message": "Initializing...", "progress": 0}, f)

    subprocess.Popen(["python", "benchmark_runner.py"], cwd=training_dir)
    return {"status": "started"}


@app.get("/benchmark/status")
async def benchmark_status():
    training_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "training")
    status_path = os.path.join(training_dir, "benchmark_status.json")
    if os.path.exists(status_path):
        with open(status_path, "r") as f:
            try:
                return json.load(f)
            except:
                return {"message": "Reading...", "progress": 0}
    return {"message": "Idle", "progress": 0}


@app.get("/benchmark/comparison")
async def benchmark_comparison():
    rep_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
    comp_path = os.path.join(rep_dir, "model_comparison_benchmark.json")
    if os.path.exists(comp_path):
        with open(comp_path, "r", encoding="utf-8") as f:
            try:
                return json.load(f)
            except Exception as e:
                return {"error": f"Failed reading benchmark json: {str(e)}"}
    return {"error": "Benchmark comparison not found. Run training/train_and_evaluate_baselines.py."}


@app.get("/benchmark/results")
async def benchmark_results():
    rep_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
    comp_path = os.path.join(rep_dir, "model_comparison_benchmark.json")
    if os.path.exists(comp_path):
        with open(comp_path, "r", encoding="utf-8") as f:
            try:
                return json.load(f)
            except:
                pass
    return {"status": "pending", "message": "Benchmark results not yet generated"}


@app.get("/health")
def health_check():
    status = isl_model.get_model_status()
    return {
        "status": "Active",
        "ready": status["ready"],
        "engine": status["engine"],
        "num_classes": status["num_classes"],
        "min_confidence": isl_model.min_confidence,
        "model_sha256": status["artifact_sha256"],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
