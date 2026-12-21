#!/bin/bash
# Always run as a subprocess; never activate or modify an existing environment.
set -Eeuo pipefail
if [[ "${LCPROP_CLEAN_ENV:-}" != yes ]]; then
  exec /usr/bin/env -i HOME="$HOME" USER="${USER:-user}" PATH=/usr/bin:/bin:/usr/sbin:/sbin TMPDIR="${TMPDIR:-/tmp}" LCPROP_CLEAN_ENV=yes /bin/bash "$0" "$@"
fi
BUNDLE="$(cd -- "$(dirname -- "$0")" && pwd)"
ROOT="$HOME/Applications/LCProp-Installations"
MODE=install
PREVIOUS=''
PROFILE="$BUNDLE/profile.json"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --root|--mode|--previous|--profile)
      [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 2; }
      case "$1" in --root) ROOT="$2";; --mode) MODE="$2";; --previous) PREVIOUS="$2";; --profile) PROFILE="$2";; esac
      shift 2;;
    --help) echo 'Install.command [--root PATH] [--mode install|reinstall|update] [--previous INSTALLATION] [--profile JSON]'; exit 0;;
    *) echo "Unknown argument: $1" >&2; exit 2;;
  esac
done
[[ "$MODE" == install || "$MODE" == reinstall || "$MODE" == update ]] || { echo 'Invalid mode' >&2; exit 2; }
[[ "$MODE" == install || -f "$PREVIOUS/receipt.json" ]] || { echo 'Reinstall/update requires --previous with a successful installer receipt.' >&2; exit 2; }
[[ "$ROOT" == /* ]] || { echo '--root must be an absolute path' >&2; exit 2; }
[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || { echo 'This bundle supports Apple silicon. Intel Macs need a separately verified dependency bundle.' >&2; exit 2; }
[[ "$(sw_vers -productVersion | cut -d. -f1)" -ge 14 ]] || { echo 'macOS 14 or later is required.' >&2; exit 2; }
[[ -f "$PROFILE" && -f "$BUNDLE/requirements.txt" && -f "$BUNDLE/installer.py" ]] || { echo 'Incomplete installer bundle' >&2; exit 2; }
DEST=''
trap 'rc=$?; echo "Installation stopped (exit $rc), line $LINENO. No existing installation was replaced. Partial files/log: ${DEST:-none}. Correct the error and rerun; a new folder will be used." >&2; exit "$rc"' ERR
mkdir -p "$ROOT"
ROOT="$(cd "$ROOT" && pwd -P)"
DEST="$(mktemp -d "$ROOT/desktop-$(date +%Y%m%d-%H%M%S)-XXXXXXXX")"
exec > >(tee "$DEST/install.log") 2>&1
printf 'Installation folder: %s\n' "$DEST"
touch "$DEST/INCOMPLETE"
mkdir "$DEST/bootstrap" "$DEST/cache" "$DEST/tmp"
export TMPDIR="$DEST/tmp" UV_CACHE_DIR="$DEST/cache" UV_PYTHON_INSTALL_DIR="$DEST/python" UV_PYTHON_BIN_DIR="$DEST/python-bin" UV_NO_CONFIG=1 UV_SYSTEM_CERTS=1 PYTHONNOUSERSITE=1
curl --fail --location --silent --show-error --connect-timeout 20 --max-time 180 --retry 2 https://github.com/astral-sh/uv/releases/download/0.13.9/uv-aarch64-apple-darwin.tar.gz -o "$DEST/bootstrap/uv.tar.gz"
[[ "$(shasum -a 256 "$DEST/bootstrap/uv.tar.gz" | awk '{print $1}')" == 5aeca67f2283f75235de40d0bd9c0a5bbc5fce23b6d48b3bf9fa1b2db08382ca ]]
tar -xzf "$DEST/bootstrap/uv.tar.gz" -C "$DEST/bootstrap"
UV="$DEST/bootstrap/uv-aarch64-apple-darwin/uv"
"$UV" python install --no-bin 3.12.13
"$UV" venv --managed-python --python 3.12.13 --seed "$DEST/.venv"
"$DEST/.venv/bin/python" -I "$BUNDLE/installer.py" --destination "$DEST" --profile "$PROFILE" --requirements "$BUNDLE/requirements.txt" --mode "$MODE" --previous "$PREVIOUS"
printf '\nSUCCESS. Open LC.command or Open PR.command in:\n%s\nNo GUI or calculation was started.\n' "$DEST"
