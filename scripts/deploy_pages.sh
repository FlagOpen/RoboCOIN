#!/usr/bin/env bash
# Publish dist/ to the gh-pages branch of the RoboCOIN repository.
#
# The build is copied into a fresh repository before committing. A clone of the
# parent repository would inherit its .gitignore, which silently drops data
# directories; a fresh repo with `git add -A -f` cannot.
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/FlagOpen/RoboCOIN.git}"
BRANCH="${BRANCH:-gh-pages}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "$ROOT"
npm run build

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
cp -R dist/. "$TMP/"
touch "$TMP/.nojekyll"

cd "$TMP"
git init -q -b "$BRANCH"
git add -A -f
git -c user.name="RoboCOIN release" -c user.email="noreply@baai.ac.cn" \
  commit -q -m "deploy: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
git remote add origin "$REPO_URL"
git push -f origin "$BRANCH"
echo "Published $BRANCH to $REPO_URL"
