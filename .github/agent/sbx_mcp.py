"""Minimal MCP server (stdio, JSON-RPC 2.0) with one tool, `run`, that executes
a command in the sbx sandbox.

Why not the Bash tool: Claude's Bash tool hands its command line to a shell on
the host, so in `sbx printf %s "$SECRET"` the host shell expands `$SECRET`
(and performs redirections such as `>> $GITHUB_ENV`) before sbx clears the
environment. This server passes the command string as a single argv element
to sbx, which runs it with `bash -c` *inside* the sandbox, where the
environment is empty. No host shell is involved.

The server is installed root-owned outside the workspace by sbx-setup.sh and
started by Claude Code with an empty environment (see implement.yml). Standard
library only; run with `python3 -I`.
"""
import json
import subprocess
import sys

SBX = "/usr/local/bin/sbx"
TIMEOUT = 1800  # seconds per command
LIMIT = 30000   # characters of output returned to the agent

TOOL = {
    "name": "run",
    "description": (
        "Run one shell command in the project's sandbox (bash -c inside a "
        "bubblewrap sandbox: no network, empty environment, the project's venv "
        "on PATH, the repository as working directory, .git read-only). "
        "Pipes, && and redirections work inside the command. Returns the exit "
        "code and the combined stdout/stderr (long output is shortened in the "
        "middle)."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {"command": {"type": "string", "description": "Shell command, e.g. python -m pytest -q tests/v1/test_radial.py"}},
        "required": ["command"],
    },
}


def run(command: str) -> str:
    try:
        proc = subprocess.run(
            [SBX, command], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, timeout=TIMEOUT, env={"PATH": "/usr/bin:/bin"},
        )
        out, code = proc.stdout.decode("utf-8", "replace"), proc.returncode
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or b"").decode("utf-8", "replace")
        code = f"timeout after {TIMEOUT} s"
    if len(out) > LIMIT:
        half = LIMIT // 2
        out = out[:half] + f"\n[... {len(out) - LIMIT} characters omitted ...]\n" + out[-half:]
    return f"exit code: {code}\n{out}"


def reply(msg_id, result=None, error=None) -> None:
    msg = {"jsonrpc": "2.0", "id": msg_id}
    if error is not None:
        msg["error"] = error
    else:
        msg["result"] = result
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            reply(None, error={"code": -32700, "message": "parse error"})
            continue
        method, msg_id = msg.get("method"), msg.get("id")
        if msg_id is None:  # notification (e.g. notifications/initialized)
            continue
        if method == "initialize":
            version = (msg.get("params") or {}).get("protocolVersion", "2024-11-05")
            reply(msg_id, {"protocolVersion": version, "capabilities": {"tools": {}},
                           "serverInfo": {"name": "sbx", "version": "1"}})
        elif method == "ping":
            reply(msg_id, {})
        elif method == "tools/list":
            reply(msg_id, {"tools": [TOOL]})
        elif method == "tools/call":
            params = msg.get("params") or {}
            command = (params.get("arguments") or {}).get("command")
            if params.get("name") != "run" or not isinstance(command, str) or not command.strip():
                reply(msg_id, error={"code": -32602, "message": "call the tool 'run' with a non-empty 'command'"})
                continue
            text = run(command)
            failed = not text.startswith("exit code: 0\n")
            reply(msg_id, {"content": [{"type": "text", "text": text}], "isError": failed})
        else:
            reply(msg_id, error={"code": -32601, "message": f"unknown method {method}"})


if __name__ == "__main__":
    main()
