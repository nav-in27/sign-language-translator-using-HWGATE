#!/usr/bin/env bash
# Run from the project root in an approved private Python 3.11 environment.
set -euo pipefail
export PYTHONUTF8=1
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'
mkdir -p runs reports data
compare_profiles() {
  for architecture in tcn fusion graph ac; do
    python -m training.experiment --model "$architecture" --data "$1" --out "$2" --epochs "$3"
  done
  if [[ "$1" == "data/include-v1" || "$1" == "data/signer-v1" ]]; then
    python -m training.experiment --model motion --data "$1" --out "$2" --epochs 52
    python -m training.experiment --model ensemble --data "$1" --out "$2"
  fi
  python -m training.nominate "$2" --stage
}
case "${1:-}" in
  include)
    python -c "from scripts.openhands import fetch; fetch('INCLUDE')"
    python -m training.include
    compare_profiles data/include-v1 runs/include 40
    ;;
  signers)
    test -d data/isl500_landmarks
    python -m training.signer_data
    compare_profiles data/signer-v1 runs/signers 25
    ;;
  sequence)
    python -m scripts.csltr_inventory
    python -m scripts.corpus
    python -m scripts.corpus_features
    python -m training.sequence_study
    python -m training.trajectory
    python -m training.aligned_ctc
    python -m training.decoder_audit
    python -m training.translation
    ;;
  spelling)
    python -m scripts.fs_collect
    python -m scripts.fs_pose
    python -m training.spelling
    ;;
  isolated)
    test -d data/additional_landmarks
    python -m training.prepare
    for architecture in fusion no_face ac; do
      python -m training.experiment --model "$architecture"
    done
    python -m scripts.dictionary_preview
    python -c 'from scripts.dictionary_preview import preview; preview(shard=2)'
    test -d data/raw_40words/hello
    test -d data/raw_40words/drink
    python -m training.external
    python -m scripts.assess --compare runs/v1
    ;;
  *) echo "Select include, signers, sequence, spelling or isolated" >&2; exit 2 ;;
esac
