#!/usr/bin/env bash
# Helper to initialize Git and push to GitHub, GitLab, Bitbucket, and SourceForge.
set -euo pipefail

GITHUB_URL="${GITHUB_URL:-https://github.com/ShoumikBalaSomu/NPK-TO-OM.git}"
GITLAB_URL="${GITLAB_URL:-https://gitlab.com/ShoumikBalaSomu/npk-to-om.git}"
BITBUCKET_URL="${BITBUCKET_URL:-https://bitbucket.org/shoumikbalasomu/npk-to-om.git}"
SOURCEFORGE_URL="${SOURCEFORGE_URL:-https://git.code.sf.net/p/npk-to-om/code}"

if [ ! -d ".git" ]; then
  git init -b main
  git add .
  git commit -m "Initial release: Soil %OM Random Forest scikit-learn Pipeline"
fi

git remote remove github 2>/dev/null || true
git remote add github "$GITHUB_URL"

git remote remove gitlab 2>/dev/null || true
git remote add gitlab "$GITLAB_URL"

git remote remove bitbucket 2>/dev/null || true
git remote add bitbucket "$BITBUCKET_URL"

git remote remove sourceforge 2>/dev/null || true
git remote add sourceforge "$SOURCEFORGE_URL"

for remote in github gitlab bitbucket sourceforge; do
  echo "Pushing main branch to $remote..."
  git push -u "$remote" main
done
