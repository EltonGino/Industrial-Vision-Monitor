#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "Creating local project directories..."
mkdir -p \
  apps/api apps/web \
  src/detection src/tracking src/ppe src/video src/rules src/events src/analytics src/storage src/utils \
  configs models data/raw data/raw/uploads data/processed data/processed/runs data/samples \
  scripts tests docs

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is required but was not found on PATH."
  exit 1
fi

if ! command -v git >/dev/null 2>&1; then
  echo "git is required to install the pinned YOLO-World CLIP dependency."
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "Creating .venv..."
  python3 -m venv .venv
fi

echo "Installing Python dependencies from requirements.txt..."
".venv/bin/python" -m pip install --upgrade pip
".venv/bin/python" -m pip install -r requirements.txt

if ! command -v npm >/dev/null 2>&1; then
  echo "npm is required for the React dashboard but was not found."
  echo "Install the current Node.js LTS release, then re-run make setup."
  exit 1
fi

echo "Installing locked frontend dependencies..."
npm --prefix apps/web ci

echo "Setup complete."
echo "Next: make verify"
