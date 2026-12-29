#!/usr/bin/env bash
# Prepares a round of the internal review in .github/workflows/implement.yml.
# Runs on the host between agent sessions; the workflow copies it to the
# runner temp dir before any agent starts, so agents cannot change it.
#
#   review-prepare.sh 1   first review of the whole change
#   review-prepare.sh 2   re-review of what the fix session changed
#
# Writes .agent/change.diff (the whole change against develop), the trusted
# checklist and, in round 2, .agent/fix.diff and .agent/previous_review.md.
# Records the tree (pre_review_tree_<round>) and a snapshot of .agent/, which
# review-read.sh restores after the review: the reviewer may only write its
# report, but mcp__sbx__run can write to the workspace. Prints skip=true to
# GITHUB_OUTPUT when there is nothing to re-review.
set -euo pipefail
round="${1:-}"
case "$round" in 1|2) ;; *) echo "usage: review-prepare.sh 1|2" >&2; exit 2 ;; esac
: "${RUNNER_TEMP:?}" "${GITHUB_OUTPUT:?}"

# Accept the agent's .agent only as a real directory before writing to it (a
# symlink could redirect the writes to a host file).
if [ -L .agent ] || [ ! -d .agent ]; then echo "::error::.agent is not a directory"; exit 1; fi
base=$(cat "$RUNNER_TEMP/diff_base")  # the trusted copy, not .agent/diff_base

git add -A
tree=$(git write-tree)
git diff --cached "$base" > "$RUNNER_TEMP/change.diff"
git diff --cached --stat "$base"
if [ "$round" = 2 ]; then
  prev=$(cat "$RUNNER_TEMP/pre_review_tree_1")
  git diff "$prev" "$tree" > "$RUNNER_TEMP/fix.diff"
  if [ ! -s "$RUNNER_TEMP/fix.diff" ]; then
    git reset -q
    echo "the fix session changed no files; no re-review"
    echo "skip=true" >> "$GITHUB_OUTPUT"
    exit 0
  fi
  echo "changed by the fix session:"
  git diff --stat "$prev" "$tree"
fi
echo "$tree" > "$RUNNER_TEMP/pre_review_tree_$round"
git reset -q

rm -f .agent/review.md .agent/change.diff .agent/checklist.md .agent/fix.diff .agent/previous_review.md
cp "$RUNNER_TEMP/change.diff" .agent/change.diff
cp "$RUNNER_TEMP/checklist.md" .agent/checklist.md  # the trusted version again
if [ "$round" = 2 ]; then
  cp "$RUNNER_TEMP/fix.diff" .agent/fix.diff
  if [ -f "$RUNNER_TEMP/internal_review.md" ]; then
    cp "$RUNNER_TEMP/internal_review.md" .agent/previous_review.md
  else
    echo "(The first review left no readable report.)" > .agent/previous_review.md
  fi
fi
# Snapshot of .agent/ (ignored by git): description, reply, task, findings and
# checklist are restored after the review. Taken after the old report is
# removed, so no stale review.md comes back.
rm -rf "$RUNNER_TEMP/agent_snapshot"
cp -a .agent "$RUNNER_TEMP/agent_snapshot"
echo "skip=false" >> "$GITHUB_OUTPUT"
