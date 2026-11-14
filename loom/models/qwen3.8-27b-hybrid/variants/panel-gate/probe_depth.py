#!/usr/bin/env python3
"""Probe depth-five admission in an overlay and restore the durable server."""

import argparse
import json
from pathlib import Path
import subprocess
import urllib.error
import urllib.request


def snapshot(url, body=None):
    request = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return {"status": response.status, "body": json.load(response)}
    except urllib.error.HTTPError as error:
        return {"status": error.code, "body": error.read().decode()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--overlay", type=Path, required=True)
    p.add_argument("--evidence", type=Path, required=True)
    a = p.parse_args()
    a.base, a.overlay, a.evidence = [x.resolve() for x in (a.base, a.overlay, a.evidence)]
    a.evidence.mkdir(parents=True, exist_ok=True)
    original = a.base / ".local/install"
    url = "http://127.0.0.1:8082"
    def manage(install, action):
        command = ["/home/ilintar/venv/bin/python", str(a.base / "tools/manage.py"),
                   "--install", str(install), "--binary", str(a.base / ".local/bin/loom-serve"),
                   "--url", url, action]
        with (a.evidence / "manage.log").open("a") as log:
            log.write(json.dumps(command) + "\n"); log.flush()
            return subprocess.run(command, stdout=log, stderr=log, timeout=960).returncode
    def save(name, value):
        (a.evidence / name).write_text(json.dumps(value, indent=2) + "\n")
    save("before.json", snapshot(url + "/v1/status"))
    if manage(original, "stop"):
        raise RuntimeError("original stop failed")
    try:
        rc = manage(a.overlay, "start")
        save("registration.json", {"returncode": rc, "snapshot": snapshot(url + "/v1/status")})
        if rc == 0:
            save("chat.json", snapshot(url + "/v1/chat/completions", {
                "model": "qwen3.8-27b", "messages": [{"role": "user", "content": "Say hello."}],
                "max_tokens": 8, "temperature": 0, "stream": False,
                "chat_template_kwargs": {"enable_thinking": False}}))
            save("after-chat.json", snapshot(url + "/v1/status"))
    finally:
        manage(a.overlay, "stop")
        rc = manage(original, "start")
        save("restored.json", {"returncode": rc, "snapshot": snapshot(url + "/v1/status")})


if __name__ == "__main__":
    main()
