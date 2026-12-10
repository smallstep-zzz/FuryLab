#!/bin/bash
# Keep only *.json and *.log of one superseded coarse-build attempt folder (approved by the user 2026-12-09).
set -e
d="$1"
case "$d" in */build_lm/*/build/attempt-*) ;; *) echo "refused: $d"; exit 1;; esac
find "$d" -type f ! -name "*.json" ! -name "*.log" -delete
find "$d" -type d -empty -delete 2>/dev/null || true
