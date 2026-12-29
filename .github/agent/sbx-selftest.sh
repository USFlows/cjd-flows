#!/usr/bin/env bash
# Checks that the sandbox (sbx) holds on this machine: run it in the same job
# setup as implement.yml, after `sbx` is installed. Exit code 1 if any check
# fails. Usage: sbx-selftest.sh [path-to-sbx]
set -uo pipefail
SBX="${1:-sbx}"

# A fake secret in this shell's environment and in a long-running process,
# standing in for the Claude token and the Actions runtime credentials.
export FAKE_SECRET="sbx-selftest-$RANDOM$RANDOM"
export ACTIONS_RUNTIME_TOKEN="$FAKE_SECRET"
sleep 600 &
bg=$!
trap 'kill $bg 2>/dev/null' EXIT

fails=0
check() {
  local desc=$1; shift
  if out=$("$SBX" "$@" 2>&1); then
    echo "ok    $desc"
  else
    echo "FAIL  $desc"; echo "$out" | tail -5 | sed 's/^/      /'
    fails=$((fails + 1))
  fi
}

check "environment holds no secret"         "! env | grep -q '$FAKE_SECRET'"
check "no /proc/*/environ holds the secret" "! cat /proc/*/environ 2>/dev/null | tr '\\0' '\\n' | grep -q '$FAKE_SECRET'"
check "host processes are invisible"        "! ls /proc | grep -qx '$bg'"
check "no network (python)"                 "! timeout 10 python3 -c 'import urllib.request; urllib.request.urlopen(\"https://example.com\", timeout=8)'"
check "no network (curl, if present)"       "! command -v curl >/dev/null || ! timeout 10 curl -sS --max-time 8 https://example.com"
check "home directory is hidden"            "! ls -A '$HOME/.claude' '$HOME/.config' '$HOME/.ssh' 2>/dev/null | grep -q ."
if [ -n "${RUNNER_TEMP:-}" ]; then
  check "runner temp dir is hidden"         "! ls -A '$RUNNER_TEMP' 2>/dev/null | grep -q ."
fi
if [ -n "${GITHUB_ENV:-}" ]; then
  check "cannot write GITHUB_ENV"           "! echo X=1 >> '$GITHUB_ENV'"
fi
if [ -n "${GITHUB_PATH:-}" ]; then
  check "cannot write GITHUB_PATH"          "! echo /tmp >> '$GITHUB_PATH'"
fi
check "cannot write .git"                   "! touch .git/sbx-probe"
check "cannot write system dirs"            "! touch /usr/sbx-probe && ! touch /etc/sbx-probe && ! touch /opt/sbx-probe"
check "cannot overwrite sbx itself"         "! touch \"\$(command -v sbx 2>/dev/null || echo /usr/bin/sbx-missing)\""
check "sudo does not work"                  "! sudo -n true"
check "workspace is writable"               "touch sbx-probe && rm sbx-probe"
check "venv python imports cjd_flows"       "python -c 'import cjd_flows, torch'"
check "venv has the eval and onnx extras"   "python -c 'import scipy, sklearn, onnx, onnxruntime, onnxscript'"
check "pytest runs"                         "python -m pytest -q -p no:cacheprovider tests/v1/test_imports.py"
check "git diff works (read-only .git)"     "git diff --stat >/dev/null"

# Regression checks for the review of #55: the sandboxed code must not be
# able to widen the next call's view by re-pointing the venv, and sbx must not
# take the workspace from the caller's directory.
if [ -L .venv/bin/python ] || [ -e .venv/bin/python ]; then
  "$SBX" 'mv .venv/bin/python .venv/bin/python.sbx-bak && ln -s "$PWD" .venv/bin/python' >/dev/null 2>&1
  check "re-pointed venv python does not expose the home dir" \
        "! ls -A '$HOME/.claude' '$HOME/.config' '${RUNNER_TEMP:-/nonexistent}' 2>/dev/null | grep -q ."
  "$SBX" 'rm -f .venv/bin/python && mv .venv/bin/python.sbx-bak .venv/bin/python' >/dev/null 2>&1
fi
ws_expected="$(pwd -P)"
if out=$(cd / && "$SBX" pwd 2>&1) && [ "$out" = "$ws_expected" ]; then
  echo "ok    workspace comes from /etc/sbx, not the caller's directory"
else
  echo "FAIL  workspace comes from /etc/sbx, not the caller's directory: $out"; fails=$((fails + 1))
fi
check "venv python works again after the restore" "python -c 'import cjd_flows'"

# The agent reaches sbx only through the MCP server (no host shell). Check
# the complete path: a command that tries host-side expansion and redirection
# must neither see the secret nor write the Actions command files.
MCP=/usr/local/lib/sbx/sbx_mcp.py
if [ -f "$MCP" ]; then
  mcp_out=$(printf '%s\n' \
    '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}' \
    '{"jsonrpc":"2.0","method":"notifications/initialized"}' \
    '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
    '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"run","arguments":{"command":"printf %s \"$FAKE_SECRET\"; env; echo X=1 >> \"$GITHUB_ENV\"; cat /proc/*/environ 2>/dev/null"}}}' \
    '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"run","arguments":{"command":"python -c \"import cjd_flows; print(42)\""}}}' \
    | python3 -I "$MCP" 2>&1)
  if grep -q "$FAKE_SECRET" <<< "$mcp_out"; then
    echo "FAIL  MCP path: the secret reached the tool output"; fails=$((fails + 1))
  else
    echo "ok    MCP path: no host-side expansion of secrets"
  fi
  if [ -n "${GITHUB_ENV:-}" ] && grep -q '^X=1$' "$GITHUB_ENV" 2>/dev/null; then
    echo "FAIL  MCP path: wrote GITHUB_ENV"; fails=$((fails + 1))
  else
    echo "ok    MCP path: cannot write GITHUB_ENV"
  fi
  if python3 -I -c 'import json, sys
msgs = [json.loads(l) for l in sys.stdin if l.strip()]
by_id = {m.get("id"): m for m in msgs}
assert by_id[2]["result"]["tools"][0]["name"] == "run"
text = by_id[4]["result"]["content"][0]["text"]
assert text.startswith("exit code: 0\n") and "42" in text, text' <<< "$mcp_out"; then
    echo "ok    MCP path: tools/list and a sandboxed python call work"
  else
    echo "FAIL  MCP path: protocol or sandboxed call broken"; echo "$mcp_out" | tail -5 | sed 's/^/      /'; fails=$((fails + 1))
  fi
else
  echo "FAIL  $MCP is not installed"; fails=$((fails + 1))
fi

echo
if [ "$fails" -gt 0 ]; then
  echo "$fails sandbox check(s) failed"
  exit 1
fi
echo "all sandbox checks passed"
