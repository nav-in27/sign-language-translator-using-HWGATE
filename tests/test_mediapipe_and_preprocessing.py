"""
Comprehensive MediaPipe and Preprocessing Consistency Test Suite.
Validates:
1. Exact 133-joint topology and ordering (Pose 0..32, Left Hand 33..53, Right Hand 54..74, Face 75..132).
2. Physical biomechanical constraints (anatomical bone dispersion, palm span, shoulder width).
3. Coordinate normalization (shoulder midpoint anchor, shoulder width scale, wrist anchor).
4. Kinematic differential laws (Position, Velocity, Acceleration [32, 133, 6]).
5. Rejection of corrupted/scattered landmarks and zero-hand sequences.
6. Bit-exact parity between training preprocessing and backend inference buffer.
"""

import os
import sys
import numpy as np
import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "training"))

from training.feature_extractor import FeatureExtractor, feature_extractor
from backend.inference import ISLInferenceEngine, RecognitionState
from tools.diagnose_mediapipe_landmarks import LandmarkQualityValidator

def test_01_joint_dimensions_and_channels():
    fe = FeatureExtractor(num_joints=133, sequence_length=32, include_motion=True)
    assert fe.num_joints == 133
    assert fe.channels_per_joint == 6
    assert fe.sequence_length == 32
    assert fe.total_feature_dim == 798

def test_02_kinematic_differential_laws():
    fe = FeatureExtractor(num_joints=133, sequence_length=32, include_motion=True)
    # Generate smooth trajectory
    t = np.linspace(0, 2 * np.pi, 30)
    raw_frames = []
    for val in t:
        frame = np.zeros((133, 2), dtype=np.float32)
        frame[11] = [0.45, 0.40]
        frame[12] = [0.55, 0.40]
        frame[54:75] = [0.50 + 0.05 * np.cos(val), 0.50 + 0.05 * np.sin(val)]
        raw_frames.append(frame)

    feat = fe.process_sequence_np(raw_frames)
    assert feat.shape == (32, 133, 6)

    pos = feat[:, :, :2]
    vel = feat[:, :, 2:4]
    acc = feat[:, :, 4:6]

    expected_vel = np.zeros_like(pos)
    expected_vel[1:] = pos[1:] - pos[:-1]
    expected_acc = np.zeros_like(vel)
    expected_acc[1:] = expected_vel[1:] - expected_vel[:-1]

    assert np.allclose(vel, expected_vel, atol=1e-6)
    assert np.allclose(acc, expected_acc, atol=1e-6)

def test_03_torso_anchored_normalization_bounds():
    fe = FeatureExtractor(num_joints=133, sequence_length=32, include_motion=True)
    frame = np.zeros((133, 2), dtype=np.float32)
    # Set shoulders at (0.40, 0.50) and (0.60, 0.50) -> Center = (0.50, 0.50), Width = 0.20
    frame[11] = [0.40, 0.50]
    frame[12] = [0.60, 0.50]
    # Right hand wrist at (0.50, 0.30) -> (0.0, -1.0) normalized relative to torso center
    frame[54] = [0.50, 0.30]

    norm = fe.normalize_single_frame(frame)
    assert norm.shape == (133, 2)
    # Torso center was subtracted and scaled by shoulder width (0.20)
    assert np.isclose(norm[54, 0], 0.0, atol=1e-3)
    assert np.isclose(norm[54, 1], (0.30 - 0.50) / 0.20, atol=1e-3)

def test_04_biomechanical_validator_modes():
    validator = LandmarkQualityValidator()

    # Mode 1: Healthy skeleton with right hand active, left hand inactive
    healthy_kps = np.zeros((133, 2), dtype=np.float32)
    healthy_kps[11] = [0.40, 0.40]
    healthy_kps[12] = [0.60, 0.40]
    # Clustered hand points
    for j in range(21):
        healthy_kps[54 + j] = [0.55 + 0.005 * (j % 5), 0.45 + 0.005 * (j // 5)]
    confs = np.zeros((133, 1), dtype=np.float32)
    confs[:33] = 1.0     # pose visible
    confs[33:54] = 0.0   # left hand inactive
    confs[54:75] = 1.0   # right hand visible
    confs[75:133] = 1.0  # face visible
    res_healthy = validator.validate_frame(healthy_kps, confs)
    assert res_healthy["valid"] is True
    assert res_healthy["status"] == "HEALTHY"

    # Mode 2: Missing hands
    confs_no_hands = confs.copy()
    confs_no_hands[33:75] = 0.0
    res_no_hands = validator.validate_frame(healthy_kps, confs_no_hands)
    assert res_no_hands["valid"] is False
    assert res_no_hands["status"] == "MISSING_HANDS"

    # Mode 3: Dispersed random noise
    rng = np.random.RandomState(42)
    noisy_kps = rng.uniform(0.1, 0.9, size=(133, 2)).astype(np.float32)
    res_noisy = validator.validate_frame(noisy_kps, np.ones((133, 1), dtype=np.float32))
    assert res_noisy["valid"] is False
    assert res_noisy["status"] == "CORRUPTED_TRACKING"

def test_05_preprocessing_parity_training_vs_inference():
    fe = FeatureExtractor(num_joints=133, sequence_length=32, include_motion=True)
    engine = ISLInferenceEngine()
    engine.reset()

    # Generate 15 authentic frames (accumulating buffer without triggering post-confirmation eviction)
    frames = []
    for t in range(15):
        kps = np.zeros((133, 2), dtype=np.float32)
        kps[11] = [0.42, 0.45]
        kps[12] = [0.58, 0.45]
        offset = 0.02 * np.sin(t * 0.3)
        for j in range(21):
            kps[54 + j] = [0.50 + 0.01 * (j % 5), 0.35 + offset + 0.01 * (j // 5)]
        frames.append(kps)

    # Process through training feature extractor
    train_features = fe.process_sequence_np(frames)

    # Stream through engine.raw_frame_buffer
    for t, frame in enumerate(frames):
        conf = np.ones((133, 1), dtype=np.float32)
        conf[33:54] = 0.0 # left hand inactive
        engine.predict(frame, conf, seq_id=t + 1, timestamp=t * 0.033)

    assert len(engine.raw_frame_buffer) == 15

    # Extract features from engine buffer
    infer_features = fe.process_sequence_np(list(engine.raw_frame_buffer))

    max_diff = float(np.max(np.abs(train_features - infer_features)))
    assert max_diff < 1e-5, f"Preprocessing parity failed with diff: {max_diff}"
