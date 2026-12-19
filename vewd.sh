#!/bin/bash
# Image Viewer - pass a folder as argument, or edit DEFAULT_FOLDER below

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DEFAULT_FOLDER="$SCRIPT_DIR/../../output/vewd"

if [ -z "$1" ]; then
    python3 "$SCRIPT_DIR/viewer.py" "$DEFAULT_FOLDER"
else
    python3 "$SCRIPT_DIR/viewer.py" "$1"
fi
