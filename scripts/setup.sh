#!/usr/bin/env bash
# Set up a fresh workspace for claude-dj. Safe to run more than once.
#   - ffmpeg: decoding and MP3 encoding
#   - rubberband: tempo and pitch changes (bundled inside pedalboard; the CLI is optional)
#   - librosa, pedalboard, pyloudnorm: analysis, effects, loudness
set -euo pipefail
cd "$(dirname "$0")/.."

need_apt=()
command -v ffmpeg >/dev/null 2>&1 || need_apt+=(ffmpeg)
command -v rubberband >/dev/null 2>&1 || need_apt+=(rubberband-cli)
if ((${#need_apt[@]})); then
  if command -v apt-get >/dev/null 2>&1; then
    SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
    $SUDO apt-get update -qq || true
    for pkg in "${need_apt[@]}"; do
      $SUDO apt-get install -y -qq "$pkg" >/dev/null || echo "note: could not install $pkg"
    done
  elif command -v brew >/dev/null 2>&1; then
    for pkg in "${need_apt[@]}"; do brew install "${pkg%-cli}" || true; done
  fi
fi
command -v ffmpeg >/dev/null 2>&1 || { echo "ffmpeg is required and could not be installed" >&2; exit 1; }

python3 -m pip install -q -e ".[dev]"

python3 - <<'PY'
import pedalboard, librosa, pyloudnorm, shutil
print(f"claude-dj ready: librosa {librosa.__version__}, pedalboard {pedalboard.__version__}, "
      f"ffmpeg {'ok' if shutil.which('ffmpeg') else 'MISSING'}, "
      f"rubberband CLI {'ok' if shutil.which('rubberband') else 'not installed (pedalboard has it built in)'}")
PY
