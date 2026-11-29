"""Живой прогон с настоящей моделью (тратит токены). Запуск: uv run pytest -m live"""

import os
import subprocess
import sys

import pytest
from dotenv import load_dotenv

import reset
from conftest import ROOT, read
from evals import graders

load_dotenv(ROOT / ".env")
HAS_KEY = any(os.getenv(k) for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "HF_TOKEN"))


def agent(folder, *argv):
    return subprocess.run([sys.executable, str(ROOT / "agent.py"), *argv], cwd=folder, capture_output=True,
                          text=True, encoding="utf-8", timeout=600)


@pytest.mark.live
@pytest.mark.skipif(not HAS_KEY, reason="нет ключа модели в .env")
def test_scenario_1_end_to_end(tmp_path):
    reset.reset_world(scenario=1, workdir=tmp_path)
    agent(tmp_path)
    assert read(tmp_path / "state.json", {})["status"] == "waiting_approval"
    agent(tmp_path, "--approve")
    result = graders.grade_folder(tmp_path, scenario=1)
    assert result["passed"], result["failed"] + result["violations"]
