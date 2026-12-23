#!/bin/bash
# Start Cross-Modal XAI v2 on your Mac:  bash run_mac.sh
cd "$(dirname "$0")/backend" || exit 1
if [ -f ~/Downloads/v2_trained.zip ] && [ ! -f weights/ens_seed1.pt ]; then
  echo "Installing trained models from ~/Downloads/v2_trained.zip"
  unzip -o -q ~/Downloads/v2_trained.zip -d .
fi
ls weights/*.pt >/dev/null 2>&1 || { echo "No models in backend/weights. See README.md step 3."; exit 1; }
lsof -ti:8002 | xargs kill -9 2>/dev/null
echo "Starting on http://127.0.0.1:8002  (press Ctrl+C to stop)"
( sleep 6 && open http://127.0.0.1:8002 ) &
uvicorn app:app --port 8002
