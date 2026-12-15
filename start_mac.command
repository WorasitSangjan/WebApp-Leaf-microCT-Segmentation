#!/bin/bash
# Double-click in Finder to set up and open the Leaf CT Segmentation App.
# Everything it installs (Python, libraries, models) stays inside this folder.
set -euo pipefail

setup_dir=
finish() {
  status=$?
  if [[ -n "$setup_dir" ]]; then
    /bin/rm -rf -- "$setup_dir"
  fi
  if [[ "$status" -ne 0 && -t 0 ]]; then
    printf '\nThe Leaf CT Segmentation App could not start. You can retry by opening this file again.\n'
    read -r -p 'Press Return to close this window. ' || true
  fi
}
trap finish EXIT

cd -- "$(dirname -- "$0")"
python=.venv/bin/python
ready() {
  [[ -x "$python" ]] && "$python" -B -c 'import sys; assert sys.version_info >= (3, 10)
import gradio, torch, transformers, segmentation_models_pytorch, scipy' >/dev/null 2>&1
}

printf 'Checking the Leaf CT Segmentation App setup on this Mac.\n'
if ! ready; then
  if [[ "$(uname -m)" != arm64 ]]; then
    printf 'Automatic setup needs an Apple silicon Mac (M1 or newer).\nOn other computers, use the Google Colab option in the README.\n' >&2
    exit 1
  fi
  if ! permission=$(/usr/bin/osascript <<'APPLESCRIPT'
set setupMessage to "The Leaf CT Segmentation App needs Python and some libraries before it can open." & return & return
set setupMessage to setupMessage & "Choose Install to download them into this folder. Setup needs an internet connection and takes a few minutes."
try
    set response to display dialog setupMessage with title "Set up Leaf CT Segmentation App" buttons {"Cancel", "Install"} default button "Install" cancel button "Cancel"
    return button returned of response
on error number -128
    return "Cancel"
end try
APPLESCRIPT
  ); then
    printf 'Could not show the setup prompt. Open start_mac.command from Finder to try again.\n' >&2
    exit 1
  fi
  if [[ "$permission" != Install ]]; then
    printf 'Setup canceled. Open start_mac.command again whenever you are ready.\n'
    exit 0
  fi
  printf 'Setting up. Keep this window open while Python and the libraries are installed.\n'

  app_data="$PWD/.leafct"
  mkdir -p -- "$app_data"
  export UV_PYTHON_INSTALL_DIR="$app_data/python"
  export UV_CACHE_DIR="$app_data/uv-cache"
  export UV_PYTHON_INSTALL_BIN=0

  # Download the official uv installer tool and check it before running it.
  uv_version=0.13.9
  uv_target=uv-aarch64-apple-darwin
  uv_sha256=5aeca67f2283f75235de40d0bd9c0a5bbc5fce23b6d48b3bf9fa1b2db08382ca
  setup_dir=$(mktemp -d "$app_data/setup.XXXXXX")
  archive="$setup_dir/$uv_target.tar.gz"
  /usr/bin/curl --fail --silent --show-error --location --proto '=https' \
    --retry 2 --connect-timeout 15 --output "$archive" \
    "https://github.com/astral-sh/uv/releases/download/$uv_version/$uv_target.tar.gz"
  if ! printf '%s  %s\n' "$uv_sha256" "$archive" | /usr/bin/shasum -a 256 --check --status; then
    printf 'The setup download could not be verified. Please open this file again to retry.\n' >&2
    exit 1
  fi
  /usr/bin/tar -xzf "$archive" -C "$setup_dir" "$uv_target/uv"
  uv="$setup_dir/$uv_target/uv"

  "$uv" venv --no-config --allow-existing --managed-python --python 3.11 .venv
  "$uv" pip install --no-config --python "$python" -r requirements.txt
  if ! ready; then
    printf 'Some libraries are missing after setup.\n' >&2
    exit 1
  fi
  /bin/rm -rf -- "$setup_dir"
  setup_dir=
fi

printf 'Opening the Leaf CT Segmentation App in your browser.\nKeep this window open while you work. Close it to stop the app.\n'
export LEAFCT_OPEN_BROWSER=1
"$python" -B -u app.py "$@"
