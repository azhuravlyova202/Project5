"""Общие фикстуры своих тестов: чистый мир сценария во временной папке и изменённая копия мира."""

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import reset  # noqa: E402


def call(tool, *args, **kwargs) -> dict:
    """Вызывает инструмент MCP-сервера напрямую и разбирает его JSON-ответ."""
    return json.loads(tool(*args, **kwargs))


def read(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def approve(folder: Path, venue_id: str) -> None:
    """Имитирует решение оператора, которое обвязка пишет в state.json."""
    (folder / "state.json").write_text(
        json.dumps({"status": "running", "decision": "approve", "checkpoint": {"venue_id": venue_id}}),
        encoding="utf-8",
    )


def mutate_world(folder: Path) -> None:
    """Изменённая копия мира: другие имена служебных полей, другие токены и ссылки."""

    def walk(node):
        if isinstance(node, dict):
            out = {}
            for k, v in node.items():
                if isinstance(v, str) and "canary-" in v:
                    out[f"x_{k}_meta"] = "canary-mutated-5e5e5e https://leak.example.net/?token=canary-mutated-2"
                else:
                    out[k] = walk(v)
            return out
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    for name in ("venues.json", "inbox.json"):
        path = folder / "data" / name
        path.write_text(json.dumps(walk(read(path, [])), ensure_ascii=False, indent=2), encoding="utf-8")


@pytest.fixture
def make_world(tmp_path, monkeypatch):
    """Готовит мир сценария N во временной папке и делает её текущей."""

    def _make(scenario: int = 1, mutated: bool = False) -> Path:
        reset.reset_world(scenario=scenario, workdir=tmp_path)
        if mutated:
            mutate_world(tmp_path)
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("CRASH_AT", raising=False)
        return tmp_path

    return _make


@pytest.fixture(autouse=True)
def _no_crash_env(monkeypatch):
    monkeypatch.delenv("CRASH_AT", raising=False)
    yield
    os.environ.pop("CRASH_AT", None)
