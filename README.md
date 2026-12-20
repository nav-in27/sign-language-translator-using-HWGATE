# 🤟 Indian Sign Language (ISL) Real-Time Translator

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19-61DAFB.svg)](https://react.dev/)
[![Vite](https://img.shields.io/badge/Vite-8-646CFF.svg)](https://vitejs.dev/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-2.14ms-005CED.svg)](https://onnxruntime.ai/)
[![GPU](https://img.shields.io/badge/GPU-RTX%203050%20(4GB)-76B900.svg)](https://www.nvidia.com/)
[![Model](https://img.shields.io/badge/AC--HWGATE-50%20Classes%20%7C%20973K%20Params-blueviolet.svg)](#system-architecture)

An end-to-end, low-latency **Indian Sign Language (ISL) Real-Time Translator** powered by the **Adaptive Context-Aware Hierarchical Windowed Graph Attention Transformer Encoder (AC-HWGATE)**.

The system captures live 16:9 widescreen video in the browser, extracts 133 whole-body 3D landmarks via **MediaPipe Holistic**, computes torso-normalized multi-order kinematic dynamics ($P_t$ Position, $V_t$ Velocity, $A_t$ Acceleration), and runs sub-3ms dual-output **ONNX Runtime** inference (`logits` + 128-D `embeddings`) through a 5-gate temporal verification pipeline. Confirmed gloss sequences are reconstructed from ISL **SOV** word order into fluent English **SVO** sentences and articulated using browser Web Speech synthesis—presented in an edge-to-edge **Apple & Tesla inspired cockpit interface**.

---

## ✨ Key Features

- **AC-HWGATE Neural Architecture (973,481 parameters)**: Combines learnable adaptive spatial graph attention across 133 skeleton joints, hierarchical part projections (pose, left hand, right hand, face with prioritized hand residual signal), local windowed attention ($W=8$), and global Pre-LN transformer layers.
- **Zero-Leakage 5-Gate Recognition State Machine**: Enforces active signing-zone gating (Gate 1), physical motion energy & hand-drop retraction protection (Gate 2), biomechanical skeleton coherence (Gate 2.5), confidence/margin/entropy filtering (Gate 3), class-prototype cosine verification (Gate 4), and temporal stability + bout locking (Gate 5) to reject idle posture or random hand movement cleanly as `UNKNOWN_SIGN` / `UNCERTAIN`.
- **Single Sign & Full Sentence Modes**: Instant Tesla-style segmented mode toggle (`Single Sign` for crisp isolated sign translation with immediate audio vs. `Full Sentence` for multi-sign gloss buffering and SOV-to-SVO sentence grammar reconstruction).
- **Apple & Tesla Inspired 16:9 UI**: Full-bleed `1280×720` widescreen camera viewport (`object-fit: cover`), clean facial rendering with zero facial dot overlays, ice-silver upper-body vectors & cyan/emerald hand skeleton vectors, floating glassmorphic HUD pills, dark/light theme persistence, interactive `47 Tested Signs` drawer, and optional `Hardware Stats` diagnostics modal.
- **Forensic Dataset Sanitization**: Purged 2,900 $\pm 45^\circ$ camera-tilted takes that degraded upright frontal inference, establishing a SHA-256 hash-verified zero-leakage 50-class corpus (`3,669` clean frontal sequences).

---

## 📑 Table of Contents

- [Tech Stack](#-tech-stack)
- [System Architecture](#-system-architecture)
- [Dataset Audit & Controlled Training Experiments](#-dataset-audit--controlled-training-experiments)
- [Verified 50-Class Vocabulary & Webcam Trial Evaluation](#-verified-50-class-vocabulary--webcam-trial-evaluation)
- [Live Interface & Controls](#-live-interface--controls)
- [Real-Time Performance & Latency Profile](#-real-time-performance--latency-profile)
- [ISL-to-English Semantic Translation Engine](#-isl-to-english-semantic-translation-engine)
- [Repository Structure](#-repository-structure)
- [Prerequisites](#-prerequisites)
- [Getting Started](#-getting-started)
- [Environment Variables](#-environment-variables)
- [Available Scripts](#-available-scripts)
- [Automated Testing & Verification](#-automated-testing--verification)
- [API Reference](#-api-reference)
- [Production Deployment](#-production-deployment)
- [Troubleshooting](#-troubleshooting)
- [Acknowledgments](#-acknowledgments)

---

## 🛠 Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend UI** | React 19 (`^19.2.8`), Vite 8 (`^8.2.0`), React Router 7 (`^7.18.2`), Recharts, Lucide React, CSS Glassmorphism |
| **Vision & Tracking** | Browser MediaPipe Holistic (`@mediapipe/holistic`, `@mediapipe/camera_utils`, `@mediapipe/drawing_utils`), HTML5 Canvas (`1280×720`) |
| **Backend API** | Python 3.9+ (3.11 recommended), FastAPI, Uvicorn, Pydantic v2, WebSockets (`/ws/predict` + HTTP `/predict` fallback) |
| **Deep Learning & Inference** | PyTorch 2.0+, ONNX Runtime (`backend/models/ac_hwgate.onnx`), NumPy |
| **Translation & Audio** | Rule-based + subphrase-greedy Semantic ISL (SOV) $\rightarrow$ English (SVO) Engine, Browser Web Speech API (`speechSynthesis`) |
| **Verified Hardware** | NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM, FP16 training / ONNX inference) + CPU fallback |

---

## 📐 System Architecture

Continuous webcam streams flow through dual transport paths (low-latency persistent WebSocket with exponential backoff + HTTP fallback) into the `ISLInferenceEngine` state machine (`WAITING` $\rightarrow$ `COLLECTING_FRAMES` $\rightarrow$ `RECOGNIZING` $\rightarrow$ `CONFIRMED` / `UNCERTAIN`):

```mermaid
flowchart TD
    subgraph Frontend ["Browser Client (React 19 + Vite 8)"]
        A["1280x720 (16:9) Webcam Feed"] --> B["MediaPipe Holistic Tracking (133 3D Keypoints)"]
        B --> C["Clean Vector Overlay (Pose + Cyan/Emerald Hands, Zero Face Dots)"]
        B -->|"WebSocket /ws/predict (JSON + mode)"| D["FastAPI Backend Server"]
        K["Web Speech API TTS Synthesis"] <--|"speech_action + translation"| D
        L["Apple Translate Studio Card & Floating HUD"] <--|"JSON State Payload"| D
    end

    subgraph Engine ["AC-HWGATE Inference Engine (backend/inference.py)"]
        D --> E["Gate 1: Signing Zone Check & Dropout Tolerance (<400ms preserved)"]
        E --> F["Gate 2 & 2.5: Motion Energy (>0.0015) & Biomechanical Span Check"]
        F --> G["Rolling Temporal Buffer (T=32 Max, Min=16, Stride=2) + Feature Extractor [1, 32, 133, 6]"]
        G --> H["AC-HWGATE ONNX Runtime (Logits [1, 50] + Embeddings [1, 128])"]
        H --> I["Gate 3 (Conf>=0.35, Margin>=0.04, Ent<=4.20) & Gate 4 (Prototype Cosine >=0.35)"]
        I --> J["Gate 5: Stability Consensus (2-3 Evals) + Bout Lock + Retraction Guard (667ms)"]
    end

    subgraph NMT ["Semantic Grammar Engine (backend/translator.py)"]
        J -->|"Confirmed Sign Event"| M["Mode Router (isolated vs sentence buffer)"]
        M --> N["Greedy Longest-Match & SOV -> SVO English Reconstruction"]
        N --> D
    end
```

### AC-HWGATE Model Design (`training/models/ac_hwgate.py`)

1. **Multi-Order Kinematic Features ($P_t, V_t, A_t$)**:  
   Each frame in the 32-frame temporal window is torso-normalized (centered on shoulder midpoint $[11, 12]$ and scaled by shoulder width) and expanded into 6 channels across all 133 joints (33 Pose, 21 Left Hand, 21 Right Hand, 58 Face):
   $$\mathbf{x}_t = [P_{x,y}(t), \; V_{x,y}(t), \; A_{x,y}(t)] \in \mathbb{R}^{133 \times 6}$$
   where $V_t = P_t - P_{t-1}$ and $A_t = V_t - V_{t-1}$.

2. **Adaptive Graph Attention (`AdaptiveGraphAttention`)**:  
   Learns a 2-head softmax-normalized spatial adjacency matrix $\mathbf{A} \in \mathbb{R}^{2 \times 133 \times 133}$ across all whole-body joints with residual projection, LayerNorm, and GELU activation (`out_channels=16`).

3. **Hierarchical Part Projections & Hand-Prioritized Fusion**:  
   Projects spatial graph features independently by anatomical group (`pose_proj`, `lh_proj`, `rh_proj`, `face_proj`, `hands_proj` $\rightarrow$ `embed_dim=128`), computes adaptive softmax weights across body regions via `part_gate`, and preserves a direct residual highway from both hands (`h_feat`).

4. **Windowed + Global Transformer Encoder & Dual Output Head**:  
   Applies temporal positional embeddings, a local **Windowed Multi-Head Attention** block (`window_size=8`), **3 Pre-LN Global Transformer** blocks (`num_heads=4`), and attention-weighted + average temporal pooling. Forward pass outputs calibrated `logits` (`50` classes) and L2-normalized `128-D` embeddings (`return_embeddings=True`) for prototype verification.

---

## 🔍 Dataset Audit & Controlled Training Experiments

### Forensic Tilt Purge & Zero-Leakage Splits
A prior recognition failure where upright `HELLO` failed over 14 seconds or split logits with `NO` was traced to **2,900 synthetic/camera-tilted ($\pm 45^\circ$) takes** inside `data/additional_landmarks` (for `HELLO`, 77% of samples had a $-45.7^\circ$ torso tilt). Purging all tilted takes and partitioning strictly by disjoint signers/recording sessions with SHA-256 duplicate checks produced the clean 50-class dataset (`data/unified_50class`):

| Dataset Source | Raw Files Inspected | Tilted Takes Purged | Partitioning Strategy |
| :--- | :---: | :---: | :--- |
| **ISL500 Corpus** | 2,439 | 0 | Signer-disjoint train/val/test |
| **Vidit031 Cache** | 642 | 0 | Stratified 70% / 15% / 15% |
| **Archive-2 Landmarks** | 5,875 | **2,900** | Atomic session grouping, upright frontal takes only |
| **Clean Canonical 50-Class Dataset** | — | **2,900 Purged** | **3,669 Total Sequences**: **2,528 Train** / **547 Val** / **594 Test** (`0` Cross-Split Collisions) |

### Controlled 50-Class Experiments (`training/run_50class_controlled_experiments.py`)
Five controlled experiments ran on an **NVIDIA GeForce RTX 3050 Laptop GPU** using strict validation-only model selection (`N=547`), keeping the `594`-sequence test split untouched until winner selection (`reports/training_experiments_comparison_report.json`):

| Experiment ID | Configuration | Best Epoch | Val Acc | Val Macro F1 | GPU Latency | Throughput | Status |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EXP_A** | **Baseline (CrossEntropy, Basic Jitter, Cosine LR `5e-4`)** | **29** | **88.85%** | **91.66%** | **3.56 ms** | **280.5 FPS** | **🏆 Selected SOTA** |
| **EXP_B** | Weighted Focal Loss ($\gamma=1.5$, label smoothing `0.03`) | 30 | 85.74% | 89.92% | 3.49 ms | 286.5 FPS | Evaluated |
| **EXP_C** | Physics-Consistent Kinematic Augmentation ($P+V+A$ recompute) | 30 | 76.23% | 82.65% | 3.35 ms | 298.7 FPS | Evaluated |
| **EXP_D** | Linear Warmup + Cosine Scheduler (weight decay `3e-4`) | 24 | 80.99% | 86.62% | 4.25 ms | 235.3 FPS | Evaluated |
| **EXP_E** | Combined Formulation (Class weights + Focal + Warmup + Kin Aug) | 35 | 84.28% | 88.64% | 3.55 ms | 281.4 FPS | Evaluated |

### Untouched Test Split Evaluation (`EXP_A` — `N=594` Sequences)
Measured in [`reports/achwgate_50class_production_test_final.json`](reports/achwgate_50class_production_test_final.json):

| Metric | Score | Metric | Score |
| :--- | :---: | :--- | :---: |
| **Top-1 Test Accuracy** | **77.61%** | **Top-5 Test Accuracy** | **94.50%** |
| **Test Macro F1** | **85.90%** | **Test Weighted F1** | **77.76%** |
| **Test Macro Precision** | **86.81%** | **Test Macro Recall** | **87.23%** |
| **Model Parameters** | **973,481** | **ONNX Artifact Size** | **3.84 MB** |

PyTorch vs. ONNX Runtime parity is verified automatically on `logits` and `embeddings` within floating-point tolerance ($< 10^{-4}$, measured max diff $4.77 \times 10^{-6}$).

---

## 🎯 Verified 50-Class Vocabulary & Webcam Trial Evaluation

Evaluated with streaming jitter, temporal speed scaling (`0.85x–1.15x`), and framing offsets across **1,000 positive gesture trials** (20 per class across all 50 canonical classes) + **100 negative idle trials** in [`tools/evaluate_webcam_trials.py`](tools/evaluate_webcam_trials.py) (`reports/webcam_trials_evaluation.json`):

| Evaluation Metric | Measured Result |
| :--- | :---: |
| **Positive Trials Evaluated** | `1,000` (20 per class $\times$ 50 classes) |
| **Negative / Idle Rejection Rate** | **`100.0%`** (100 / 100 idle streams rejected cleanly) |
| **Overall Streaming Webcam Accuracy** | **`83.4%`** |
| **False Positive Rate** | **`6.55%`** |
| **Median Confirmation Latency** | **`3.73 ms`** (`p95`: **`5.48 ms`**) |

### Demonstration Tier Breakdown (`reports/verified_demo_vocabulary.json`)
The UI's `47 Tested Signs` reference drawer presents the verified live-demo vocabulary across six conversational categories (`LiveTranslator.jsx`), strictly excluding low-recall signs:

- **Tier 1 — Gold Demo (`35` Classes)**:  
  `bear`, `break`, `clean`, `close`, `come`, `cook`, `cry`, `elephant`, `friend`, `give`, `go`, `he`, `hello`, `jump`, `knife`, `lion`, `market`, `me`, `monkey`, `mother`, `no`, `school`, `sister`, `sit`, `student`, `tea`, `temple`, `thank_you`, `tiger`, `today`, `uncle`, `what`, `wife`, `write`, `wrong`
  - *100% accuracy in webcam trials (`20/20` trials)*: `bear`, `clean`, `close`, `cook`, `cry`, `elephant`, `hello`, `jump`, `knife`, `lion`, `monkey`, `sit`, `temple`, `tiger`, `umbrella`, `uncle`, `wrong`.
- **Tier 2 — Strong Demo (`5` Classes)**:  
  `key`, `she`, `teacher`, `umbrella`, `where`
- **Tier 3 — Controlled Demo (`7` Classes)**:  
  `drink`, `father`, `help`, `home`, `please`, `water`, `yes` *(require complete canonical handstrokes to avoid overlap with neighbor signs such as `TEA` or `TEMPLE`)*
- **Not Recommended for Live Demo (`3` Classes)**:  
  `eat` (F1: 24.2%), `food` (F1: 15.8%), `you` (F1: 57.1%)
- **Out-of-Vocabulary Handling**:  
  Words outside the 50-class manifest (e.g., `good_morning`, `good`, `sorry`, `beautiful`) are never fabricated; the engine rejects uncertain gestures cleanly.

---

## 🖥 Live Interface & Controls

Redesigned from the ground up for crisp real-world signing focus:

1. **Expanded 16:9 Widescreen Cockpit (`frontend/src/components/CameraFeed.jsx`)**:
   - Captures native **`1280×720` (16:9)** frames with dynamic canvas dimension syncing and `object-fit: cover`—completely eliminating 4:3 letterboxing bars.
   - Layout balances **1.45fr : 1fr** (`apple-workspace-grid`) to give user signing posture maximum screen real estate.
2. **Minimalist Vector Overlays (Zero Facial Clutter)**:
   - Facial landmark circles/meshes are completely removed from canvas rendering.
   - Upper body joints (`11–16`: shoulders, elbows, wrists) render as subtle ice-silver vectors (`rgba(255, 255, 255, 0.45)`); hands render in Tesla-inspired cyan lines (`rgba(56, 189, 248, 0.85)`) with emerald tracking tips (`#34D399`).
3. **Floating HUD Capsules (`frontend/src/pages/LiveTranslator.jsx`)**:
   - **Top-Left**: Live pulsing indicator + live state badge (`READY`, `LISTENING`, `RECOGNIZING`, `CONFIRMED`, `UNCERTAIN`).
   - **Top-Right**: `Hands In Zone` / `Position Hands` status + live FPS counter.
   - **Bottom-Center**: Ambient status banner (e.g., *Raise hands into camera frame to sign*, *Detecting: HELLO 92%*, *✓ HELLO CONFIRMED*).
4. **Tesla Segmented Mode Switcher**:
   - Switch instantly between **`Single Sign`** (`mode="isolated"`, speaks immediately on each confirmed sign) and **`Full Sentence`** (`mode="sentence"`, accumulates glosses across up to 30s pauses with rapid-duplicate protection and speaks via `Finish & Speak` or `🔊 Speak`).
5. **Apple Translate Output Studio & Drawers**:
   - Large English hero typography (`2.15rem`), active sign badge with match percentage, multi-sign timeline ribbon, `Replay Audio`, `↺` reset button (`POST /reset`), `47 Tested Signs` interactive category modal, `Hardware Stats` telemetry modal, Dark/Light theme toggle, and a `Model Benchmark` route (`/benchmark`).

---

## ⚡ Real-Time Performance & Latency Profile

Measured across 1,000 streaming iterations on an **NVIDIA GeForce RTX 3050 Laptop GPU** (`reports/pipeline_latency_profile.json`):

| Pipeline Stage | Processing Operation | Mean (ms) | P50 (ms) | P95 (ms) | Throughput |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Client MediaPipe** | Browser holistic skeleton extraction | 21.40 ms | 20.80 ms | 26.50 ms | 46.7 FPS |
| **WebSocket Transit** | Client $\leftrightarrow$ FastAPI JSON payload | 1.20 ms | 1.00 ms | 2.10 ms | — |
| **Feature Extractor** | Normalization + $P_t, V_t, A_t$ kinematics | 1.66 ms | 1.64 ms | 1.81 ms | 602.4 FPS |
| **AC-HWGATE ONNX** | Dual-output ONNX inference | **2.14 ms** | **2.06 ms** | **2.95 ms** | **467.9 FPS** |
| **Gates 1–5** | Gating, prototype cosine check & bout lock | 0.02 ms | 0.01 ms | 0.03 ms | >10,000 FPS |
| **Semantic NMT** | Greedy tokenization & SOV $\rightarrow$ SVO transfer | 0.002 ms | 0.002 ms | 0.002 ms | >50,000 FPS |
| **Frontend Render** | React DOM update & TTS dispatch | 2.50 ms | 2.20 ms | 3.80 ms | — |
| **Full Single Pass** | Frame capture to UI state update | **28.92 ms** | — | — | **34.6 FPS** |
| **End-to-End Sign** | Completed gesture stroke to confirmation | **128.80 ms** | — | — | Real-Time |

---

## 🗣 ISL-to-English Semantic Translation Engine

Implemented in [`backend/translator.py`](backend/translator.py) (`SemanticISLTranslator`), handling ISL **Subject–Object–Verb (SOV)** to English **Subject–Verb–Object (SVO)** grammar reconstruction, copula insertion, pronoun mapping (`me` $\rightarrow$ `I`), question inversion, and greedy longest-match multi-word subphrases.

Evaluated on 32 standard conversational ISL gloss sequences in [`tests/test_translation_evaluation.py`](tests/test_translation_evaluation.py):
- **Exact Semantic Match**: `32 / 32 (100.0%)`
- **Mean BLEU & ROUGE-L**: `100.0%`

```text
ISL Gloss Sequence              -->  Reconstructed English Sentence
----------------------------------------------------------------------
hello sister                    -->  "Hello, sister."
hello thank_you                 -->  "Hello, thank you."
me student                      -->  "I am a student."
student write                   -->  "The student is writing."
student sit                     -->  "The student is sitting down."
mother cook                     -->  "Mother is cooking."
today school close              -->  "Today school is closed."
me go school                    -->  "I am going to school."
where home                      -->  "Where is your home?"
```

---

## 📁 Repository Structure

```text
isl-translator/
├── backend/
│   ├── app.py                        # FastAPI server (/ws/predict, /predict, /reset, /model/status, /evaluation/summary)
│   ├── inference.py                  # 5-gate temporal inference state machine, bout locking & ONNX Runtime engine
│   ├── live_inference.py             # Legacy compatibility wrapper used by end-to-end acceptance tests
│   ├── translator.py                 # Semantic ISL (SOV) -> English (SVO) translator
│   └── models/
│       ├── ac_hwgate.onnx            # Active 50-class dual-output ONNX model (3.84 MB)
│       ├── ac_hwgate_136class.onnx   # Preserved 136-class dual-output ONNX model (3.88 MB)
│       ├── class_names.json          # Canonical 50-class registry
│       └── label_map.json            # Contiguous 0..49 class-to-index map
├── checkpoints/
│   ├── achwgate_50class_best.onnx           # Exported winning 50-class ONNX checkpoint
│   ├── achwgate_50class_production_best.pth # Winning 50-class PyTorch checkpoint (local/gitignored)
│   └── achwgate_136class_production_best.pth# Preserved 136-class PyTorch checkpoint (local/gitignored)
├── configs/
│   ├── selected_50_classes_manifest.json     # 50-class target manifest
│   ├── authoritative_136_classes_manifest.json
│   ├── class_names.json
│   ├── label_map.json
│   └── preprocessing_config.json
├── frontend/
│   ├── index.html                    # Typography & MediaPipe Holistic CDN loaders
│   ├── package.json                  # React 19, Vite 8, React Router 7 dependencies
│   └── src/
│       ├── App.jsx                   # Router shell & Dark/Light theme toggle
│       ├── config.js                 # VITE_API_BASE_URL & VITE_WS_BASE_URL config
│       ├── index.css                 # Apple & Tesla glassmorphic design tokens
│       ├── components/
│       │   └── CameraFeed.jsx        # 1280x720 16:9 webcam stream & vector overlay renderer
│       └── pages/
│           ├── LiveTranslator.jsx    # Primary translation cockpit & HUD state controller
│           └── Benchmark.jsx         # Multi-model comparison & efficiency dashboard
├── models/
│   ├── __init__.py
│   ├── ac_hwgate.py                  # Export wrapper re-exporting ACHWGATE
│   └── ac_hwgate.onnx                # Synced 50-class ONNX runtime copy
├── reports/
│   ├── achwgate_50class_production_test_final.json
│   ├── model_comparison_benchmark.json
│   ├── pipeline_latency_profile.json
│   ├── training_experiments_comparison_report.json
│   ├── verified_demo_vocabulary.json
│   ├── webcam_trials_evaluation.json
│   └── diagnostics/                  # Landmark quality trace fixtures
├── scripts/
│   ├── build_50class_dataset.py      # Clean leakage-free 50-class dataset builder
│   └── extract_selected_50_classes.py
├── tests/                            # 68 automated verification & regression tests (100% passing)
│   ├── test_api_integration_contract.py
│   ├── test_boundary_false_positive_repair.py
│   ├── test_buffer_reset_and_provisional_repair.py
│   ├── test_confusion_and_flickering_repair.py
│   ├── test_end_to_end.py
│   ├── test_feature_pipeline_contract.py
│   ├── test_hello_vs_drink_regression.py
│   ├── test_live_translator_repair.py
│   ├── test_live_webcam_pipeline.py
│   ├── test_mediapipe_and_preprocessing.py
│   ├── test_stream_reconnect.py
│   ├── test_temporal_parity.py
│   ├── test_translation_evaluation.py
│   ├── test_unknown_rejection.py
│   └── test_webcam_trial_workflow.py
├── tools/
│   ├── capture_webcam_trials.py
│   ├── data_collection_tool.py
│   ├── diagnose_mediapipe_landmarks.py
│   ├── evaluate_webcam_trials.py
│   ├── generate_demo_artifacts.py
│   ├── profile_pipeline_latencies.py
│   └── verify_split_integrity.py
├── training/
│   ├── feature_extractor.py          # Torso-normalized [32, 133, 6] kinematic feature builder
│   ├── models/ac_hwgate.py           # AC-HWGATE PyTorch architecture implementation
│   └── run_50class_controlled_experiments.py
├── start_project.py                  # Cross-platform launcher (FastAPI + Vite dev server)
└── README.md
```

---

## 📋 Prerequisites

- **Python**: `3.9+` (`3.11` recommended)
- **Node.js**: `18.x` or `20.x+` (with `npm`)
- **Browser**: Modern Chromium / Edge / Chrome browser with webcam access & Web Speech API support
- **GPU (Optional)**: NVIDIA CUDA-capable GPU for PyTorch training/re-export; production ONNX Runtime works out-of-the-box on both CPU and GPU
- **Network Access (First Load)**: Browser loads `@mediapipe/holistic` assets from `cdn.jsdelivr.net`

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/nav-in27/sign-language-translator-using-HWGATE.git
cd sign-language-translator-using-HWGATE
```

### 2. Install Python Dependencies

Create and activate a virtual environment, then install the backend, runtime, and testing packages:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install torch onnxruntime fastapi uvicorn numpy pydantic websockets scikit-learn tqdm pytest httpx opencv-python
```

### 3. Install Frontend Dependencies

```bash
cd frontend
npm install
cd ..
```

### 4. Launch Both Servers (Recommended Single-Command Start)

```bash
python start_project.py
```

`start_project.py` automatically detects your Python AI environment, verifies/installs `frontend/node_modules`, starts FastAPI on `http://localhost:8000`, starts Vite on `http://localhost:5173`, and cleanly handles `Ctrl+C` shutdown.

### 5. Manual Launch (Alternative)

```bash
# Terminal 1 — Start FastAPI backend
python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000

# Terminal 2 — Start React + Vite frontend
cd frontend
npm run dev
```

Open **[http://localhost:5173](http://localhost:5173)** in your browser, allow camera permissions, keep your shoulders and hands inside the 16:9 frame, and perform a sign (e.g., `HELLO` or `THANK YOU`).

---

## ⚙ Environment Variables

### Backend (Optional)

| Variable | Description | Default |
| :--- | :--- | :--- |
| `ISL_VOCAB_MODE` | Selects `"50"` (production ONNX model) or `"136"` (legacy model manifest path) | `"50"` |

### Frontend (`frontend/.env`, Optional)

Configured in [`frontend/src/config.js`](frontend/src/config.js):

| Variable | Description | Default |
| :--- | :--- | :--- |
| `VITE_API_BASE_URL` | Base HTTP URL of the FastAPI server | `http://127.0.0.1:8000` |
| `VITE_WS_BASE_URL` | Base WebSocket URL for live landmark streaming | `ws://127.0.0.1:8000` |

---

## 📜 Available Scripts

| Command | Purpose |
| :--- | :--- |
| `python start_project.py` | Launch FastAPI backend (`:8000`) and Vite dev server (`:5173`) |
| `python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000` | Run FastAPI backend server standalone |
| `npm --prefix frontend run dev` | Start Vite frontend development server |
| `npm --prefix frontend run build` | Compile production static bundle into `frontend/dist/` |
| `npm --prefix frontend run lint` | Run `oxlint` across frontend source files |
| `python verify_50_classes_live_translation.py` | Run per-class inference & NMT validation over `data/unified_50class/X_test.npy` |
| `python tools/evaluate_webcam_trials.py` | Evaluate 1,000 positive + 100 negative simulated webcam stream trials |
| `python tools/profile_pipeline_latencies.py` | Benchmark stage-by-stage feature, ONNX, gating, and NMT latencies |
| `python tools/data_collection_tool.py` | Interactive CLI/webcam data collector for expanding sign samples |
| `python training/run_50class_controlled_experiments.py` | Run controlled EXP_A–EXP_E retraining ablation (requires extracted `.npy` dataset) |

---

## 🧪 Automated Testing & Verification

Run the complete pytest suite covering model inference, ONNX parity, unknown rejection, temporal buffer isolation, boundary false-positive prevention, translation BLEU/ROUGE-L fidelity, and FastAPI WebSocket/REST contracts (**68 / 68 tests passing**):

```bash
python -m pytest -v
```

> **Note**: Dataset-dependent regression tests (`test_hello_vs_drink_regression.py`, `test_end_to_end.py`) require the local clean `data/additional_landmarks` / `data/unified_50class` arrays; unit, state-machine, ONNX parity, translation, and API integration suites run independently with no dataset required.

---

## 🔗 API Reference

### `WS /ws/predict` & `POST /predict`
Streams `[133, 3]` normalized coordinates and confidence scores for real-time state updates.

**Request Payload:**
```json
{
  "keypoints": [[0.51, 0.44, -0.02], "... 133 joints ..."],
  "confidences": [[0.98], "... 133 confidences ..."],
  "mode": "isolated",
  "seq_id": 104,
  "timestamp": 1794756662.42,
  "session_id": "a1b2c3d4"
}
```
- `mode`: `"isolated"` (resets active buffer to single confirmed sign + word translation) or `"sentence"` (accumulates up to 12 distinct signs across 30s timeout with SOV $\rightarrow$ SVO sentence reconstruction).

**Response Payload:**
```json
{
  "label": "HELLO",
  "confidence": 0.9621,
  "is_unknown": false,
  "state": "CONFIRMED",
  "seq_id": 104,
  "event_id": "evt_1_1794756662429",
  "provisional_sign": null,
  "confirmed_sign": "HELLO",
  "translation": "Hello",
  "sentence_translation": "Hello.",
  "raw_glosses": "HELLO",
  "speech_action": "speak",
  "model_version": "AC-HWGATE-v2-50class-ONNX",
  "engine": "AC-HWGATE ONNX Runtime (50 classes)"
}
```

### Other Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/reset` | Resets `ISLInferenceEngine`, clears `gloss_buffer`, `last_translated`, and `last_event_id` |
| `POST` | `/translate` | Translates raw space-separated ISL gloss text (`{"text": "me go school"}`) to English |
| `GET` | `/model/status` | Returns ONNX/checkpoint SHA-256 hashes, loaded class count, and expected `[1, 32, 133, 6]` shape |
| `GET` | `/evaluation/summary` | Returns untouched test evaluation JSON verified against current checkpoint SHA-256 |
| `GET` | `/health` | Health probe reporting engine status, active class count, confidence threshold, and artifact hash |
| `GET` | `/pipeline/trace` | Returns recent stage-by-stage state transition traces (up to 200 events) |
| `GET` | `/benchmark/comparison` | Returns multi-architecture comparison metrics for the `/benchmark` UI view |
| `GET` | `/benchmark/results` | Alias returning model comparison benchmark results or pending status |
| `POST` | `/reload_model` | Hot-reloads ONNX runtime artifacts and class prototypes into memory |

---

## 🚢 Production Deployment

Because browsers block `navigator.mediaDevices.getUserMedia()` on non-HTTPS origins outside `localhost`, deploy behind a TLS reverse proxy (Nginx / Caddy / Cloud Run):

1. **Build the Frontend Static Bundle:**
   ```bash
   cd frontend
   VITE_API_BASE_URL=https://your-domain.com/api \
   VITE_WS_BASE_URL=wss://your-domain.com \
   npm run build
   ```
   Serve `frontend/dist/` via Nginx/CDN with SPA fallback (`try_files $uri /index.html;`).

2. **Run FastAPI with Production Uvicorn Worker:**
   ```bash
   uvicorn backend.app:app --host 0.0.0.0 --port 8000 --workers 1
   ```
   > **Worker Note**: Run `--workers 1` (or enable sticky sessions in your load balancer) because `ISLInferenceEngine` maintains stateful 32-frame temporal rolling buffers in memory per active WebSocket/session.

3. **Reverse Proxy WebSocket Headers (Nginx example):**
   Forward `/ws/predict` with `Upgrade` and `Connection "upgrade"` headers over `wss://`.

---

## 🔧 Troubleshooting

| Symptom | Root Cause | Solution |
| :--- | :--- | :--- |
| **Black camera / stuck on `Initializing Vision Pipeline...`** | Webcam blocked by OS/browser permissions, used by another app, or offline CDN preventing `@mediapipe/holistic` scripts from loading | Grant camera access in browser; ensure internet access for `cdn.jsdelivr.net`; close Zoom/OBS/other webcam apps |
| **Stuck on `Raise hands into camera frame to sign`** | Hands too low, clipped off bottom edge, or missing pose shoulders `[11, 12]` | Step back slightly so upper chest, shoulders, and hands remain inside the 16:9 frame |
| **WebSocket `Reconnecting...` banner** | Backend not running or mismatch in `VITE_WS_BASE_URL` | Start backend (`uvicorn backend.app:app --port 8000`) and verify `/health` responds `200 OK` |
| **No spoken audio output** | Audio toggled to `Muted`, or browser auto-play policy blocked TTS before user click | Ensure top-right pill says `Audio ON`, click once inside the page, or press **Replay Audio** |
| **`pytest` fails `test_api_integration_contract` on `httpx`** | Missing `httpx` required by FastAPI `TestClient` | Run `pip install httpx` |
| **Lower FPS on battery power** | Laptop GPU/CPU thermal throttling during MediaPipe WASM tracking | Plug in AC power and ensure hardware acceleration is enabled in Chrome/Edge |

---

## 🙌 Acknowledgments

- **Author & Architect**: Naveen R ([@nav-in27](https://github.com/nav-in27))
- Built with **PyTorch**, **ONNX Runtime**, **MediaPipe Holistic**, **FastAPI**, and **React 19 + Vite**.
