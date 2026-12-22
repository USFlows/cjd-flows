#!/usr/bin/env bash
# Installs the sandbox for the implementation agent: bubblewrap, the wrapper
# /usr/local/bin/sbx and its root-owned configuration in /etc/sbx. Run from
# the checkout, after the venv is created and BEFORE the agent starts: this
# is the trusted moment at which the paths are derived, so nothing the agent
# changes later (e.g. symlinks in .venv) can widen what the sandbox sees.
set -euo pipefail

ws="$(pwd -P)"
[ -d "$ws/.git" ] || { echo "run from the checkout" >&2; exit 2; }
[ -x "$ws/.venv/bin/python" ] || { echo "create the venv first" >&2; exit 2; }

sudo apt-get update -q
sudo apt-get install -y -q bubblewrap
# Ubuntu 24.04+ restricts unprivileged user namespaces through AppArmor;
# bwrap needs them.
sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0 || true
sudo install -o root -g root -m 755 "$ws/.github/agent/sbx" /usr/local/bin/sbx
# The MCP server through which the agent calls sbx (no host shell, see
# sbx_mcp.py); root-owned outside the workspace, like sbx itself.
sudo install -d -o root -g root -m 755 /usr/local/lib/sbx
sudo install -o root -g root -m 644 "$ws/.github/agent/sbx_mcp.py" /usr/local/lib/sbx/sbx_mcp.py

# The venv's interpreter may live under $HOME (uv-managed Python, linked
# through a version alias such as cpython-3.12-... -> cpython-3.12.14-...).
# Bind the directory holding the installations, read-only.
base="$("$ws/.venv/bin/python" -c 'import sys; print(sys.base_prefix)')"
base="$(readlink -f "$base")"
binds=()
case "$base" in
  /usr|/usr/*|/opt/*) ;;  # already visible in the sandbox
  *) binds+=("$(dirname "$base")") ;;
esac

# Never bind a directory that contains the hidden places.
for dir in "${binds[@]}"; do
  for hidden in "$HOME" "${RUNNER_TEMP:-/nonexistent}" "$ws" "$HOME/.claude" "$HOME/.config"; do
    case "$hidden/" in
      "$dir"/*) echo "refusing to bind $dir: it contains $hidden" >&2; exit 1 ;;
    esac
  done
  case "$dir" in /|/home|/home/*/) echo "refusing to bind $dir" >&2; exit 1 ;; esac
  # Nor one inside them (e.g. a Python installed to $RUNNER_TEMP by setup-uv
  # >= 7): the bind would make that part of the hidden place visible.
  for hidden in "${RUNNER_TEMP:-/nonexistent}" "$HOME/.claude" "$HOME/.config" "$HOME/.ssh"; do
    case "$dir/" in
      "$hidden"/*) echo "refusing to bind $dir: it lies inside $hidden (install Python elsewhere)" >&2; exit 1 ;;
    esac
  done
done

sudo install -d -o root -g root -m 755 /etc/sbx
printf '%s\n' "$ws" | sudo tee /etc/sbx/workspace >/dev/null
printf '%s\n' "${binds[@]}" | sudo tee /etc/sbx/binds >/dev/null
sudo chown root:root /etc/sbx/workspace /etc/sbx/binds
sudo chmod 644 /etc/sbx/workspace /etc/sbx/binds
echo "sbx installed; workspace $ws; extra read-only binds: ${binds[*]:-none}"
