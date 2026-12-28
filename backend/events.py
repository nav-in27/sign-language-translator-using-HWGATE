"""Isolated sign event tracker shared by HTTP, WebSocket and replay."""

import time, uuid
from collections import deque
import numpy as np
from training.feature_extractor import feature_extractor

try:
    from backend.inference import PredictionResult
except ImportError:
    from inference import PredictionResult


class EventTracker:
    def __init__(self, model):
        self.model = model
        self.stream_policy = getattr(model, "stream_policy", None)
        self.clear()

    def clear(self):
        self.frames = deque(maxlen=self.model.window_size)
        self.history = deque(maxlen=6)
        self.held = None
        self.quiet = 0
        self.stride = 0
        self.model.raw_frame_buffer.clear()

    def step(self, frame):
        m = self.model
        t = frame.timestamp or time.time()
        seq = frame.seq_id or 0

        def emit(state, reason="", pred=None, confirmed=False, latency=None):
            m.state = state
            n = len(self.frames)
            m.event_log.append(
                dict(state=state, window_id=f"window_{seq}", seq_id=seq, reason=reason, buffer_length=n)
            )
            return PredictionResult(
                pred.label if confirmed else "UNKNOWN_SIGN",
                pred.confidence if pred is not None else 0.0,
                not confirmed,
                state=state,
                seq_id=seq,
                timestamp=t,
                session_id=frame.session_id or m.session_id,
                window_id=f"window_{seq}",
                buffer_length_after=n,
                buffer_length_before=max(0, n - 1),
                event_id=self.held if confirmed else None,
                confirmed_sign=pred.label if confirmed else None,
                provisional_sign=pred.label if pred and not pred.is_unknown and not confirmed else None,
                translation=pred.translation if confirmed else "",
                speech_action="none",
                rejection_reason=reason,
                top_predictions=pred.top_predictions if pred else [],
                latency_ms=latency or {},
                engine=m.engine_type,
            )

        if (seq and seq <= m.last_processed_seq_id) or (frame.timestamp and t < m.last_frame_timestamp):
            return PredictionResult(
                "STALE_SEQUENCE",
                0.0,
                True,
                state=m.state,
                seq_id=seq,
                session_id=frame.session_id or m.session_id,
                rejection_reason="out_of_order",
            )
        if m.last_frame_timestamp and t - m.last_frame_timestamp > m.max_frame_age_sec:
            self.clear()
        m.last_processed_seq_id = seq
        m.last_frame_timestamp = t
        x = np.asarray(frame.keypoints, dtype="float32")[:, :2]
        conf = np.asarray(frame.confidences, dtype="float32").reshape(-1)
        shoulder = np.linalg.norm(x[11] - x[12])
        pose = conf[11:13].min() >= 0.25 and shoulder > 0.05
        limit = min(0.97, float(x[11:13, 1].mean() + 1.65 * shoulder)) if pose else 0.97
        active = False
        visible_hand = False
        for j in (33, 54):
            hand = x[j : j + 21]
            if (conf[j : j + 21] >= 0.1).sum() < 16 or np.linalg.norm(hand[9] - hand[0]) < 0.008:
                hand[:] = 0
            else:
                visible_hand = True
                if np.percentile(hand[:, 1], 25) < limit:
                    active = True
        if getattr(m, "hands_only", False):
            x[:33] = 0
        if not getattr(m, "wants_face", True):
            x[75:] = 0
        if not active:
            self.quiet += 1
            if self.quiet >= 3 and self.held or self.quiet >= 5 and not visible_hand:
                self.clear()
            if visible_hand and not self.held:
                # Rest frames establish hand location before the movement starts.
                m.raw_frame_buffer.append(x)
                self.frames.append(feature_extractor.normalize_single_frame(x))
                self.history.clear()
            return emit("WAITING", "outside_signing_space")
        self.quiet = 0
        if self.held:
            return emit("WAITING", "finish_gesture")
        m.raw_frame_buffer.append(x)
        self.frames.append(feature_extractor.normalize_single_frame(x))
        self.stride += 1
        if len(self.frames) < m.min_frames:
            return emit("COLLECTING_FRAMES")
        if self.stride % m.stride:
            return emit("RECOGNIZING", "stride_skip")
        start = time.perf_counter()
        pos = np.stack(self.frames)
        # A transition into/out of zero-filled missing hands is not motion.
        raw = np.stack(m.raw_frame_buffer)[:, 33:75].reshape(len(pos), 2, 21, 2)
        visible = np.any(raw != 0, axis=(2, 3))
        valid = visible[1:] & visible[:-1]
        delta = np.abs(np.diff(raw, axis=0)).mean((2, 3))
        if not pose or not any(
            (valid[:, i].sum() >= len(pos) // 2 and np.median(delta[valid[:, i], i]) > 0.0006)
            for i in range(2)
        ):
            self.history.clear()
            return emit("UNCERTAIN", "insufficient_tracked_motion")

        def classify(window):
            grid = np.linspace(0, len(window) - 1, m.window_size)
            low = grid.astype(int)
            alpha = (grid - low)[:, None, None]
            arr = ((1 - alpha) * window[low] + alpha * window[np.ceil(grid).astype(int)]).astype(
                "float32"
            )
            return m.predict_sequence_features(feature_extractor.compute_motion_features(arr))

        inference_start = time.perf_counter()
        pred = classify(pos)
        infer_ms = 1000 * (time.perf_counter() - inference_start)
        timing = dict(model_and_gates_ms=round(infer_ms, 3))
        self.history.append(None if pred.is_unknown else pred.label)
        recent = list(self.history)
        if pred.is_unknown:
            return emit("UNCERTAIN", "rejected_window", pred, latency=timing)
        # Require agreement on a second sampling rate. No timeout can re-arm a held sign.
        policy = self.stream_policy or {}
        support = policy.get("support", 3)
        if (
            len(pos) < policy.get("minimum", 0)
            or len(recent) < support
            or len(set(recent[-support:])) != 1
            or pred.confidence < policy.get("confidence", 0)
        ):
            return emit("RECOGNIZING", "collecting_evidence", pred, latency=timing)
        inference_start = time.perf_counter()
        inner = classify(pos[::2])
        timing["model_and_gates_ms"] += round(1000 * (time.perf_counter() - inference_start), 3)
        if inner.is_unknown or inner.label != pred.label:
            return emit("UNCERTAIN", "inconsistent_temporal_views", pred, latency=timing)
        self.held = str(uuid.uuid4())
        return emit(
            "CONFIRMED",
            pred=pred,
            confirmed=True,
            latency={**timing, "window_ms": round(1000 * (time.perf_counter() - start), 3)},
        )
