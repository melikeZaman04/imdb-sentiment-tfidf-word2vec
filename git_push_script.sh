#!/usr/bin/env bash
# Small helper script to run git status, commit and push from Git Bash
cd /c/Users/zaman/OneDrive/Desktop/IMDB_Sentiment || exit 1

st=$(git status --porcelain)
echo '---GIT STATUS---'
echo "$st"
echo '---BRANCH---'
git rev-parse --abbrev-ref HEAD
echo '---REMOTE---'
git remote -v

if [ -n "$st" ]; then
  echo 'CHANGES_DETECTED'
  git add -A
  git commit -m 'Save workspace changes' || echo 'commit-failed'
  git push origin $(git rev-parse --abbrev-ref HEAD)
else
  echo 'NO_CHANGES'
fi
