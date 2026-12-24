#!/usr/bin/env bash
# Tennis serve analysis - one-time environment setup.
# Run from anywhere:  bash path/to/tennis-analyzer/setup.sh
set -euo pipefail

PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_URL="https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
RACKET_MODEL_URL="https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float32/1/efficientdet_lite0.tflite"

cd "$PROJECT"

# --- ffmpeg (every stage that opens a video goes through it) ---
for tool in ffmpeg ffprobe; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "!!! $tool is not installed. Install ffmpeg first, then run this again:"
    echo "      sudo apt install ffmpeg      # Debian, Ubuntu, WSL"
    echo "      brew install ffmpeg          # macOS"
    exit 1
  fi
done

# --- uv (installs its own Python; system python3.14 is too new for mediapipe) ---
if ! command -v uv >/dev/null 2>&1; then
  echo ">>> installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# --- python 3.12 venv ---
echo ">>> creating .venv on python 3.12"
uv venv --python 3.12

# --- packages ---
echo ">>> installing packages"
uv pip install -r requirements.txt

# --- folders + pose model ---
mkdir -p models data output cache
if [ ! -f models/pose_landmarker_full.task ]; then
  echo ">>> downloading pose model (~9 MB)"
  curl -L -o models/pose_landmarker_full.task "$MODEL_URL"
fi
if [ ! -f models/pose_landmarker_heavy.task ]; then
  echo ">>> downloading the pose model for footage from behind (~30 MB)"
  curl -L -o models/pose_landmarker_heavy.task "${MODEL_URL//full/heavy}"
fi
if [ ! -f models/efficientdet_lite0.tflite ]; then
  echo ">>> downloading racket detection model (~14 MB)"
  curl -L -o models/efficientdet_lite0.tflite "$RACKET_MODEL_URL"
fi

# --- verify ---
echo ">>> verifying"
.venv/bin/python - <<'PY'
import importlib
ok = True
for m in ("cv2", "mediapipe", "numpy", "scipy", "soundfile", "PIL", "yaml", "tqdm"):
    try:
        mod = importlib.import_module(m)
        print(f"  {m:12} {getattr(mod, '__version__', 'ok')}")
    except Exception as e:
        ok = False
        print(f"  {m:12} FAILED: {e}")
print("\nAll good." if ok else "\nSomething failed above.")
PY

echo
echo "Done. Now file your first video, straight off the phone:"
echo "  .venv/bin/python ingest.py ~/Downloads/PXL_*.mp4 --angle side --copy"
echo "or drop one in $PROJECT/data/ named  side_<name>.mp4  or  rear_<name>.mp4"
echo "No video yet?  .venv/bin/python samples.py fetch"
