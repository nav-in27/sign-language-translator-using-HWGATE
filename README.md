# Indian Sign Language Translator

A local research application for recognizing Indian Sign Language (ISL) from webcam video. The React and Vite frontend captures video and extracts MediaPipe landmarks for both hands, face, and body. A FastAPI service receives landmark frames by WebSocket and runs ONNX Runtime inference. The interface shows recognition status, predictions, glosses, English drafts, vocabulary details, and browser text-to-speech controls.

Recognition, translation, and speech are separate stages. Isolated-sign recognition uses the selected profile vocabulary. Continuous signing and fingerspelling are experimental modes with separate sequence models. English drafts need user review and confirmation before speaking.

## Current capabilities

- **Base model:** AC-HWGATE with 50 labels. This is the profile available in a clean GitHub checkout.
- **INCLUDE lab:** 262 isolated-sign labels, with trained TCN and motion ensemble checkpoints available as local research artifacts. The ensemble is used for manually delimited whole signs. The TCN remains the streaming model.
- **Hands lab:** 26 labels trained from a subset of the ISL500 data.
- **Continuous lab:** Experimental ISL-to-gloss sequence recognition.
- **Fingerspelling:** Experimental ISL fingerspelling recognition over 37 output symbols.
- **Vocabulary explorer:** Shows labels and metadata for model profiles installed on the local machine.
- **Webcam trials:** Optional local recording of silent, consented trials for offline evaluation.

Profiles and counts shown in the application depend on the corresponding local artifacts. The repository does not include private participant recordings or research model weights. The base ONNX model is included. The base prototype bank is absent from the public checkout, so its UI indicates that prototype filtering is off. Other confidence, margin, temporal, and landmark quality checks remain active.

## Requirements

- Windows 10/11, macOS, or Linux
- Python 3.11
- Node.js 22.12 or later
- A webcam for live recognition
- Internet access on first frontend setup so MediaPipe assets can be copied from installed npm packages

The tested training machine used an NVIDIA RTX 3050 Laptop GPU with 4 GB VRAM. The application can run inference on CPU. Training profiles depends on their datasets, checkpoints, and compute availability.

## Install and run

From the repository root, create a Python virtual environment, install the project research requirements, install frontend dependencies, and start the local services.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-research.txt
npm.cmd --prefix frontend ci
.\.venv\Scripts\python start_project.py
```

### macOS or Linux

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-research.txt
npm --prefix frontend ci
.venv/bin/python start_project.py
```

Open the local studio at [http://127.0.0.1:5173](http://127.0.0.1:5173). The backend health endpoint is [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health). The active model, vocabulary, and readiness information are available at [http://127.0.0.1:8000/model/status](http://127.0.0.1:8000/model/status).

Allow browser camera access. Keep the upper body and both hands visible. In isolated mode, start the camera and sign in front of it. Enable **Capture whole sign** to set a manual start and finish boundary around one sign. Review the resulting gloss and English draft before confirming speech.

## Model artifacts

The application can use local research artifacts under `runs/`. These files are intentionally not part of the public Git repository.

To enable INCLUDE, Hands lab, continuous, or fingerspelling profiles, first obtain or generate the compatible datasets, checkpoints, vocabulary manifests, and export files documented in [ACCURACY.md](ACCURACY.md), [DATA_SOURCES.md](DATA_SOURCES.md), and [RESULTS.md](RESULTS.md). The [Kaggle and Colab notebook](notebooks/INCLUDE_GPU.ipynb) provides a private GPU workflow for the INCLUDE isolated-sign experiments. It does not provide FDMSE access. FDMSE requires institutional access and approval.

Do not copy an arbitrary checkpoint into a profile. Labels, class-index ordering, preprocessing, model weights, and prototypes must match the model registry. Profile startup checks model and prototype hashes.

## Evaluation

The figures below describe research runs recorded in this repository. They are not a guarantee of performance for a new signer or webcam setup.

| Evaluation | Previous model | New model |
|---|---:|---:|
| INCLUDE isolated classification, top-1 | 70.32% | 77.56% |
| ISL500 held-out signer classification, top-1 | 85.56% | 88.06% |
| INCLUDE whole-sign correct answers, out of 802 clips | 161 | 272 |
| INCLUDE whole-sign incorrect answers, out of 802 clips | 18 | 15 |

On the 802 INCLUDE clips, the new whole-sign API returned 287 predictions and rejected 515 as uncertain. The held-out INCLUDE split groups adjacent takes but has no signer identities, and only 246 of the 262 labels occur in its test set. The ISL500 test uses three held-out signer IDs. DRINK remains difficult, with 11 of 23 test recordings ranked as DRINK by the classifier. These evaluations use pose datasets and do not establish broad, real-world ISL coverage.

The INCLUDE classifier runs faster than the full camera pipeline. The recorded 51 ms median HTTP request time begins with already-extracted landmarks. It excludes webcam capture and MediaPipe landmark extraction. See the [accuracy report](ACCURACY.md) for thresholds, abstentions, streaming evaluation, and limitations.

## Data and licensing

The dataset registry and source-by-source assessment are in [DATA_SOURCES.md](DATA_SOURCES.md). Dataset licenses vary. Some data is available for research or academic use only. Do not redistribute restricted recordings or model artifacts. The publicly downloaded OpenHands INCLUDE pose archive is attributed in the dataset notes and training notebook.

## Tests and developer commands

Run the project checks from the repository root.

### Windows PowerShell

```powershell
.\.venv\Scripts\python -m pytest -q
npm.cmd --prefix frontend run lint
npm.cmd --prefix frontend run build
```

### macOS or Linux

```bash
.venv/bin/python -m pytest -q
npm --prefix frontend run lint
npm --prefix frontend run build
```

Some integration and historical regression tests require local videos, checkpoints, or generated feature files that are not included in the public repository. The accuracy-pipeline tests cover model registry checks, calibration selection, feature ablations, notebook contents, and webcam ZIP validation.

Training entry points and experiment commands are documented in [ACCURACY.md](ACCURACY.md). Keep private data under the ignored `data/` and `runs/` directories. Use environment variables for local configuration and credentials.
