#!/usr/bin/env bash
# Release gate. Fails unless the tree is ready to be tagged as VERSION:
#   - Cargo.toml and Cargo.lock both carry VERSION
#   - CHANGELOG.md has a "## [VERSION]" section with content
#   - benchmarks/PERFORMANCE_LOG.md has an entry for vVERSION
#     (a measured run, or an explicit "vVERSION — not benchmarked: <reason>" line)
#
#   scripts/release-check.sh 0.1.5          # full gate (used by the release workflow)
#   scripts/release-check.sh v0.1.5         # same, leading "v" is accepted
#   scripts/release-check.sh --consistency-only
#        # CI on every push: Cargo.toml == Cargo.lock, and CHANGELOG has the current
#        # version or an [Unreleased] section
set -euo pipefail
cd "$(dirname "$0")/.."

cargo_version() { sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -n 1; }
lock_version() {
  awk '/^name = "qwen4-engine"$/ { getline; gsub(/version = |"/, ""); print; exit }' Cargo.lock
}

errors=0
fail() { echo "release-check: $*" >&2; errors=$((errors + 1)); }

toml_v=$(cargo_version)
lock_v=$(lock_version)
[[ -n "$toml_v" ]] || fail "could not read version from Cargo.toml"
[[ "$toml_v" == "$lock_v" ]] || fail "Cargo.lock has version '$lock_v' but Cargo.toml has '$toml_v' (run cargo build and commit Cargo.lock)"

changelog_has() { grep -Eq "^## \[$(printf '%s' "$1" | sed 's/\./\\./g')\]" CHANGELOG.md; }

if [[ "${1:-}" == "--consistency-only" ]]; then
  [[ -f CHANGELOG.md ]] || fail "CHANGELOG.md is missing"
  if [[ -f CHANGELOG.md ]] && ! changelog_has "$toml_v" && ! grep -q '^## \[Unreleased\]' CHANGELOG.md; then
    fail "CHANGELOG.md has neither a [$toml_v] nor an [Unreleased] section"
  fi
  [[ $errors -eq 0 ]] && echo "release-check: consistent (version $toml_v)"
  exit $(( errors > 0 ))
fi

version="${1:-}"
version="${version#v}"
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+([-+].*)?$ ]] || { echo "usage: $0 <version> | --consistency-only" >&2; exit 2; }

[[ "$toml_v" == "$version" ]] || fail "Cargo.toml version is '$toml_v', expected '$version'"

if ! changelog_has "$version"; then
  fail "CHANGELOG.md has no '## [$version]' section"
else
  notes=$(scripts/release-notes.sh "$version")
  [[ -n "$(tr -d '[:space:]' <<<"$notes")" ]] || fail "CHANGELOG.md section [$version] is empty"
fi

if ! grep -Fq "v$version" benchmarks/PERFORMANCE_LOG.md; then
  fail "benchmarks/PERFORMANCE_LOG.md has no entry for v$version (add a benchmark run, or a line 'v$version — not benchmarked: <reason>')"
fi

if [[ $errors -gt 0 ]]; then
  echo "release-check: $errors problem(s); not ready to release v$version" >&2
  exit 1
fi
echo "release-check: v$version is ready"
