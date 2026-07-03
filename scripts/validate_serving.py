#!/usr/bin/env python3
"""Static validation of the Module 6 serving artifacts (no GPU/vLLM needed).

Checks that are possible WITHOUT running a server:
    * docker-compose.yml parses and declares the vedaz-vllm service + GPU reservation.
    * JSON request payloads are valid JSON with the required OpenAI fields.
    * Referenced files (Dockerfile, scripts, examples) exist.
    * Shell scripts pass `bash -n` (syntax) and the Python client `py_compile`s.

This validates *structure*, not a live deployment. It never starts vLLM.
Exit code 0 = all static checks passed.
"""

from __future__ import annotations

import json
import py_compile
import subprocess
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
SERVING = REPO / "serving"


def _ok(msg: str) -> None:
    print(f"  ✓ {msg}")


def _fail(errors: list[str], msg: str) -> None:
    print(f"  ✗ {msg}")
    errors.append(msg)


def validate_compose(errors: list[str]) -> None:
    print("docker-compose.yml:")
    path = SERVING / "docker-compose.yml"
    data = yaml.safe_load(path.read_text())
    services = data.get("services", {})
    if "vedaz-vllm" not in services:
        _fail(errors, "service 'vedaz-vllm' missing")
        return
    svc = services["vedaz-vllm"]
    _ok("service 'vedaz-vllm' present")
    # GPU reservation
    devices = (
        svc.get("deploy", {})
        .get("resources", {})
        .get("reservations", {})
        .get("devices", [])
    )
    if any("gpu" in d.get("capabilities", []) for d in devices):
        _ok("GPU reservation declared")
    else:
        _fail(errors, "no GPU device reservation")
    # healthcheck + port + shm
    (
        _ok("healthcheck present")
        if "healthcheck" in svc
        else _fail(errors, "no healthcheck")
    )
    _ok("shm_size set") if svc.get("shm_size") else _fail(errors, "shm_size not set")
    if any(str(p).endswith(":8000") or ":8000" in str(p) for p in svc.get("ports", [])):
        _ok("port 8000 published")
    else:
        _fail(errors, "port 8000 not published")


def validate_json_payloads(errors: list[str]) -> None:
    print("JSON request payloads:")
    payload = SERVING / "examples" / "chat_request.json"
    try:
        body = json.loads(payload.read_text())
    except json.JSONDecodeError as exc:
        _fail(errors, f"{payload.name} invalid JSON: {exc}")
        return
    for field in ("model", "messages"):
        if field in body:
            _ok(f"{payload.name} has '{field}'")
        else:
            _fail(errors, f"{payload.name} missing '{field}'")
    if (
        isinstance(body.get("messages"), list)
        and body["messages"]
        and body["messages"][0].get("role") == "system"
    ):
        _ok("payload opens with a system (guardrail) message")
    else:
        _fail(errors, "payload does not open with a system message")


def validate_files_exist(errors: list[str]) -> None:
    print("referenced files:")
    required = [
        SERVING / "Dockerfile",
        SERVING / "docker-compose.yml",
        SERVING / "launch_vllm.sh",
        SERVING / "healthcheck.sh",
        SERVING / "examples" / "chat_completion.sh",
        SERVING / "examples" / "streaming_completion.sh",
        SERVING / "examples" / "list_models.sh",
        SERVING / "examples" / "openai_client.py",
        REPO / "hosting_vllm.md",
    ]
    for f in required:
        (
            _ok(f.relative_to(REPO).as_posix())
            if f.exists()
            else _fail(errors, f"missing {f.relative_to(REPO).as_posix()}")
        )


def validate_shell_syntax(errors: list[str]) -> None:
    print("shell script syntax (bash -n):")
    for sh in sorted(SERVING.rglob("*.sh")):
        result = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
        if result.returncode == 0:
            _ok(sh.relative_to(REPO).as_posix())
        else:
            _fail(errors, f"{sh.relative_to(REPO).as_posix()}: {result.stderr.strip()}")


def validate_python(errors: list[str]) -> None:
    print("python client compiles:")
    client = SERVING / "examples" / "openai_client.py"
    try:
        py_compile.compile(str(client), doraise=True)
        _ok(client.relative_to(REPO).as_posix())
    except py_compile.PyCompileError as exc:
        _fail(errors, f"{client.name}: {exc}")


def main() -> int:
    errors: list[str] = []
    validate_files_exist(errors)
    validate_compose(errors)
    validate_json_payloads(errors)
    validate_shell_syntax(errors)
    validate_python(errors)
    print()
    if errors:
        print(f"FAILED: {len(errors)} issue(s)")
        return 1
    print("All static serving validations passed (DOCUMENTED, not a live deployment).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
