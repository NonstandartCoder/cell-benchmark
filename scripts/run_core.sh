#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"
SEED="${SEED:-42}"
CORE="DIC-C2DH-HeLa Fluo-N2DL-HeLa PhC-C2DL-PSC Fluo-N2DH-SIM+ PhC-C2DH-U373"

python3 -m cellbench.cli download --datasets $CORE --workers 32
python3 -m cellbench.cli convert --datasets $CORE
python3 -m cellbench.cli validate --datasets $CORE
python3 -m cellbench.cli synth-lineage
python3 -m cellbench.cli train --datasets $CORE --model-dir models/core
python3 -m cellbench.cli evaluate --datasets $CORE --model-dir models/core \
    --output-prefix "model_core_seed${SEED}"
python3 -m cellbench.cli calibrate --datasets $CORE --model-dir models/core \
    --output-prefix "calibration_seed${SEED}"
python3 -m cellbench.cli events-baseline

if [ "${SOTA:-0}" = "1" ]; then
    python3 -m cellbench.cli --experiment-config configs/pretrain.yaml train \
        --datasets $CORE Synthetic-Lineage --models foundation_big \
        --model-dir models/pretrained_backbone
    python3 -m cellbench.cli train --datasets $CORE \
        --models gns egnn foundation_big --model-dir models/core_sota
    python3 -m cellbench.cli evaluate --datasets $CORE --model-dir models/core_sota \
        --models gns egnn foundation_big --output-prefix "model_sota_seed${SEED}"
fi

python3 -m cellbench.cli leaderboard
