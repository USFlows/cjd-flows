#!/usr/bin/env bash
# Reads a round of the internal review in .github/workflows/implement.yml
# (see review-prepare.sh). Runs on the host; copied to the runner temp dir
# before any agent starts.
#
#   review-read.sh 1|2
#
# Undoes any change the reviewer made: keeps only its report, restores .agent/
# from the snapshot and the tree from the pre-review state. Copies the report
# to $RUNNER_TEMP/internal_review.md (round 1) or internal_review_2.md
# (round 2) and back to .agent/review.md for the fix session, and prints
# findings=<n|unknown> to GITHUB_OUTPUT.
set -euo pipefail
round="${1:-}"
case "$round" in 1) out=internal_review.md ;; 2) out=internal_review_2.md ;; *) echo "usage: review-read.sh 1|2" >&2; exit 2 ;; esac
: "${RUNNER_TEMP:?}" "${GITHUB_OUTPUT:?}"

raw="$RUNNER_TEMP/review_raw.md"
rm -f "$raw" "$RUNNER_TEMP/$out"
if [ ! -L .agent ] && [ -d .agent ] && [ -f .agent/review.md ] && [ ! -L .agent/review.md ]; then
  cp --no-dereference .agent/review.md "$raw"
fi
rm -rf .agent
cp -a "$RUNNER_TEMP/agent_snapshot" .agent
rm -f .agent/review.md

tree=$(cat "$RUNNER_TEMP/pre_review_tree_$round")
git add -A
if [ "$(git write-tree)" != "$tree" ]; then
  echo "::warning::the reviewer changed files; restoring the implementer's tree"
  git diff --cached --stat "$tree"
  git read-tree --reset -u "$tree"
fi
git reset -q

python3 -I - "$raw" "$RUNNER_TEMP/$out" <<'EOF' >> "$GITHUB_OUTPUT"
import os, re, shutil, sys
raw, out = sys.argv[1], sys.argv[2]
if os.path.islink(raw) or not os.path.isfile(raw):
    print("::warning::the reviewer wrote no .agent/review.md", file=sys.stderr)
    print("findings=unknown"); sys.exit(0)
shutil.copyfile(raw, out, follow_symlinks=False)
shutil.copyfile(raw, ".agent/review.md", follow_symlinks=False)
first = open(raw, encoding="utf-8", errors="replace").readline()
m = re.fullmatch(r"Findings:\s*(\d+)\s*", first)
print(f"findings={m.group(1) if m else 'unknown'}")
EOF
tail -1 "$GITHUB_OUTPUT"
