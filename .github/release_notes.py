"""Print the release notes of one version.

Usage: python3 -I .github/release_notes.py 1.2.0

The notes are the announcement docs/announcements/v1.2.0.md without its
first line (the "# <title>" heading, which becomes the release title), if the
file exists, followed by the CHANGELOG.md section of the version under a
"## Changes" heading. The section runs from its heading "## [1.2.0] - ..." to
the next "## " heading; the heading itself is left out.

With --title, print only the announcement's title (empty if there is none).

Both files come from a commit the release agent prepared, and release.yml runs
this script with a write token in its environment: a file is read only if it
is a regular file inside the checkout and no part of its path is a symlink
(e.g. not a link to /proc/self/environ).
"""
import os
import re
import stat
import sys

ROOT = os.path.realpath(os.getcwd())


def safe_read(path):
    """Text of `path` (relative to the checkout), refusing symlinks and paths outside it."""
    full = os.path.join(ROOT, path)
    if os.path.realpath(full) != os.path.normpath(full):
        sys.exit(f"{path}: refusing a path that contains a symlink or leaves the checkout")
    fd = os.open(full, os.O_RDONLY | os.O_NOFOLLOW)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        sys.exit(f"{path}: not a regular file")
    with os.fdopen(fd, encoding="utf-8") as f:
        return f.read()

args = [a for a in sys.argv[1:] if a != "--title"]
if len(args) != 1:
    sys.exit("usage: release_notes.py [--title] X.Y.Z")
version = args[0].lstrip("v")
if not re.fullmatch(r"\d+\.\d+\.\d+", version):
    sys.exit(f"not a version: {version!r}")

announcement = f"docs/announcements/v{version}.md"
title, intro = "", ""
if os.path.lexists(os.path.join(ROOT, announcement)):
    lines = safe_read(announcement).splitlines()
    if lines and lines[0].startswith("# "):
        title, lines = lines[0][2:].strip(), lines[1:]
    intro = "\n".join(lines).strip()
if "--title" in sys.argv[1:]:
    print(title)
    sys.exit(0)

lines = safe_read("CHANGELOG.md").splitlines()
start = next((i for i, line in enumerate(lines)
              if re.match(rf"## \[{re.escape(version)}\](\s|$)", line)), None)
if start is None:
    sys.exit(f"CHANGELOG.md has no section for {version}")
body = []
for line in lines[start + 1:]:
    if line.startswith("## "):
        break
    # one level down, so that the sections sit under "## Changes"
    body.append("#" + line if line.startswith("### ") else line)
changes = "\n".join(body).strip()

parts = [intro, "## Changes\n\n" + changes] if intro else [changes]
print("\n\n".join(parts))
