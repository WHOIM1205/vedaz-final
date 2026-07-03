"""Static validation of the Module 6 serving artifacts as a unit test.

Runs the same offline checks as ``scripts/validate_serving.py`` (compose parse,
JSON payloads, file existence, shell syntax, python compile). It does NOT start
vLLM or contact any server — serving is DOCUMENTED, not VERIFIED.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
SERVING = REPO / "serving"


def _load_validator():
    spec = importlib.util.spec_from_file_location(
        "validate_serving", REPO / "scripts" / "validate_serving.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestServingArtifacts:
    def test_validator_passes(self):
        assert _load_validator().main() == 0

    def test_all_required_files_exist(self):
        for rel in (
            "serving/Dockerfile",
            "serving/docker-compose.yml",
            "serving/launch_vllm.sh",
            "serving/healthcheck.sh",
            "serving/examples/openai_client.py",
            "hosting_vllm.md",
        ):
            assert (REPO / rel).exists(), rel

    def test_compose_declares_gpu(self):
        data = yaml.safe_load((SERVING / "docker-compose.yml").read_text())
        svc = data["services"]["vedaz-vllm"]
        devices = svc["deploy"]["resources"]["reservations"]["devices"]
        assert any("gpu" in d.get("capabilities", []) for d in devices)

    def test_chat_payload_has_guardrail_system(self):
        body = json.loads((SERVING / "examples" / "chat_request.json").read_text())
        assert body["messages"][0]["role"] == "system"
        assert "model" in body

    def test_hosting_doc_marks_documented_not_verified(self):
        text = (REPO / "hosting_vllm.md").read_text()
        # The doc must explicitly state it is documented, not a live deployment.
        assert "DOCUMENTED" in text and "VERIFIED" in text
        assert (
            "not VERIFIED" in text
            or "not a live deployment" in text.lower()
            or "DOCUMENTED, not VERIFIED" in text
        )
