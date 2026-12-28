# Indian Sign Language Translator

Recognize Indian Sign Language (ISL) with a webcam, review the gloss sequence and speak a confirmed English draft. The React frontend tracks hands, face and body with MediaPipe. The FastAPI backend processes landmark sequences over WebSocket and runs ONNX inference. Each model has its own searchable vocabulary.

## Run locally

Use Python 3.11 and Node.js 22.12 or later. Run these commands from the repository root in Windows PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-research.txt
npm.cmd --prefix frontend ci
.\.venv\Scripts\python start_project.py
```

Open the studio, select **Isolated**, start the camera and keep both hands and your upper body in view. The GitHub checkout loads the existing 50-label AC-HWGATE base model. Without the private prototype bank, the app displays **Prototype filter off** and uses its other rejection checks. Additional profiles appear when their compatible research artifacts are installed. [Local studio](http://127.0.0.1:5173) · [Model status](http://127.0.0.1:8000/model/status)

## Recognition results

| Research evaluation | Previous | Updated | Test set |
|---|---:|---:|---|
| INCLUDE isolated classifier, top-1 | 70.32% | 77.56% | 802 recordings, related takes grouped |
| ISL500 hands classifier, top-1 | 85.56% | 88.06% | 360 recordings from three held-out signers |
| INCLUDE whole-sign API, correct answers | 161 | 272 | Same 802 recordings |
| INCLUDE whole-sign API, incorrect answers | 18 | 15 | Same 802 recordings |

The whole-sign ensemble answered 287 times and abstained 515 times. The running API reproduced all 802 offline decisions. Median request time was 51 ms from precomputed landmarks, excluding camera capture and landmark extraction. INCLUDE has 262 trained labels, 246 represented in the test set. Signer identities were unavailable for this evaluation. [HTTP results](reports/ensemble_http.json) · [Model comparison](reports/include_models.json)

With the INCLUDE research artifacts installed, select **INCLUDE lab → Capture whole sign → Begin sign**, perform one sign, then select **Finish sign**. Automatic streaming uses the earlier temporal convolutional model because the ensemble exceeded the streaming error target. In the separate Hands lab study, DRINK ranked first in 11 of 23 trials. Independent live webcam evaluation remains pending. [Accuracy report](ACCURACY.md)

## Translation and speech

Continuous signing and fingerspelling have separate experimental sequence decoders. Continuous recognition recorded 91.76% word error on the evaluated sequences. Review the recognized glosses and edit the English draft before confirming speech. An optional webcam trial recorder saves silent clips and the expected action to a local ZIP with participant consent. [Sequence API evaluation](reports/sequence_api.json)

## Training and verification

The pipeline supports recording-group splits, signer-held-out evaluation where identities are available, resumable checkpoints, validation calibration and ONNX export. Import the notebook into a private Kaggle or Colab session with an approved GPU to fetch the public INCLUDE pose archive and train the candidate models. [GPU notebook](notebooks/INCLUDE_GPU.ipynb) · [Dataset sources and terms](DATA_SOURCES.md)

```powershell
.\.venv\Scripts\python -m pytest tests/test_accuracy_pipeline.py -q
npm.cmd --prefix frontend run lint
npm.cmd --prefix frontend run build
```

The full regression suite also exercises private video recordings, extracted landmarks and PyTorch checkpoints. Run it in the prepared research workspace. [Research results](RESULTS.md)
