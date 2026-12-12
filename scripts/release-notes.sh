#!/usr/bin/env bash
# Prints the CHANGELOG.md section for a version (without its heading).
#   scripts/release-notes.sh 0.1.5 > notes.md
set -euo pipefail
cd "$(dirname "$0")/.."
version="${1:?usage: $0 <version>}"
version="${version#v}"
awk -v v="$version" '
  /^## \[/ { if (found) exit; if (index($0, "## [" v "]") == 1) { found = 1; next } }
  found { print }
' CHANGELOG.md
