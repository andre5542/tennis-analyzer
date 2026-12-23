#!/usr/bin/env bash
# Clone reference tennis-analysis repos into ref/ for reading (NOT dependencies).
# Shallow clones, no history. Re-run to update.
#   bash fetch_refs.sh   (from anywhere; it works next to itself)
set -uo pipefail

REF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/ref"
mkdir -p "$REF_DIR"

# name|url|why it's here
REPOS=(
  "tennis_shot_recognition|https://github.com/antoinekeller/tennis_shot_recognition|Python + MoveNet. Shot segmentation via a shot/neutral classifier. Closest to our tier-2 problem."
  "tennis_pose_multitask|https://github.com/ShadowMasterAJ/Tennis-Pose-Estimation-Detection-Classification|YOLO11-pose + LSTM. GPU/research grade. Skim for keypoint smoothing only."
  "tennis_serve_analysis_app|https://github.com/adeeteya/Tennis-Serve-Analysis|Mobile app, not Python. Read only for its joint-angle conventions."
)

fail=0
for entry in "${REPOS[@]}"; do
  IFS='|' read -r name url why <<< "$entry"
  dest="$REF_DIR/$name"
  echo
  echo "=== $name"
  echo "    $why"
  if [ -d "$dest/.git" ]; then
    echo ">>> updating"
    git -C "$dest" pull --ff-only --depth 1 2>&1 | tail -2 || { echo "    update failed"; fail=1; }
  else
    echo ">>> cloning (shallow)"
    git clone --depth 1 "$url" "$dest" 2>&1 | tail -2 || { echo "    CLONE FAILED"; fail=1; }
  fi
done

# ref/ is reference material, never imported by our code - keep it out of any future repo
if [ ! -f "$REF_DIR/.gitignore" ]; then
  printf '*\n' > "$REF_DIR/.gitignore"
fi

cat > "$REF_DIR/README.md" <<'MD'
# Reference repos

Read-only. Nothing here is imported by the pipeline — these are for borrowing
ideas (joint-angle conventions, keypoint smoothing), not code paths.

See fetch_refs.sh for what each one is and why it's here.
MD

echo
echo "----"
du -sh "$REF_DIR"/*/ 2>/dev/null
if [ "$fail" -ne 0 ]; then
  echo
  echo "Some repos failed. If it's a network error, check you can reach github.com."
fi
echo
echo "Cloned to $REF_DIR"
