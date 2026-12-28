#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
node src/train.mjs "$temp/trained"
cmp model/weights.f32 "$temp/trained/weights.f32"
node tests/codec.mjs
node tests/workflow.mjs
node src/cli.mjs --replay evidence/test.json --out "$temp/output"
python3 tests/independent.py "$temp/output/report.json"
python3 tests/independent.py
if [ "${1:-}" = "--browser" ]; then
  python3 tests/browser.py
fi
