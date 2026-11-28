#!/bin/sh
# Runs once at image build time (with internet). Bakes the MiniLM embedding model into /opt/models.
set -eu
MODELS_DIR="${MODELS_DIR:-/opt/models}"
mkdir -p "$MODELS_DIR"
MODELS_DIR="$MODELS_DIR" python - <<'PY'
import os, sys
from fastembed import TextEmbedding
d = os.environ["MODELS_DIR"]
m = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", cache_dir=d)  # downloads if missing
v = list(m.embed(["build check"]))
if not v or len(v[0]) != 384:
    sys.exit("model download check failed")
print("model ready in", d)
PY
