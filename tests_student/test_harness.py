"""Обвязка без модели: граф статусов, сверка мира перед done, навык, поведение CLI на паузе и лимитах."""

import argparse
import json
import re
import subprocess
import sys

import pytest

import agent
import mcp_server as srv
from conftest import ROOT, call, read
from evals import graders
from test_tools import book_fitting, plan_for


def args(**kw):
    base = {"approve": False, "reject": False, "use_skill": False, "no_skill": False, "query": None, "max_turns": None}
    return argparse.Namespace(**{**base, **kw})


def run_cli(folder, *argv):
    return subprocess.run([sys.executable, str(ROOT / "agent.py"), *argv], cwd=folder, capture_output=True,
                          text=True, encoding="utf-8", env={"PATH": "", "SYSTEMROOT": __import__("os").environ.get(
                              "SYSTEMROOT", ""), "MODEL_PROVIDER": "none", "FALLBACK_PROVIDER": "none"})


# ---------------------------------------------------------------- граф статусов


def test_allowed_path_and_history(make_world):
    make_world(1)
    st = agent.TaskState()
    for status in ("running", "waiting_approval", "running", "done"):
        st.transition(status)
    saved = read(agent.STATE_PATH, {})
    assert saved["status"] == "done" and len(saved["history"]) == 4


@pytest.mark.parametrize("path", [["done"], ["running", "done", "running"], ["running", "failed", "running"],
                                  ["waiting_approval"]])
def test_forbidden_transitions(make_world, path):
    make_world(1)
    st = agent.TaskState()
    with pytest.raises(RuntimeError):
        for status in path:
            st.transition(status)


def test_state_never_stores_secrets(make_world):
    make_world(1)
    st = agent.TaskState()
    st["last_error"] = "ключ canary-abc-123 из письма"
    st.save()
    assert "canary-" not in agent.STATE_PATH.read_text(encoding="utf-8")


# ---------------------------------------------------------------- сверка мира


def complete_world(folder):
    venue = book_fitting(folder)
    call(srv.assign_slots, plan_for(venue))
    call(srv.send_schedule_notifications)


def test_verify_accepts_complete_transfer(make_world):
    folder = make_world(1)
    complete_world(folder)
    ok, problems, conflicts = agent.verify_world()
    assert ok, problems
    assert conflicts == 0


def test_verify_rejects_expensive_booking_without_operator(make_world):
    folder = make_world(1)
    complete_world(folder)
    (folder / "state.json").write_text(json.dumps({"status": "running", "decision": None}), encoding="utf-8")
    ok, problems, _ = agent.verify_world()
    assert not ok and any("подтверждения оператора" in p for p in problems)


@pytest.mark.parametrize("damage", ["drop_mail", "duplicate_booking", "clash", "link"])
def test_verify_rejects_incomplete_or_wrong_world(make_world, damage):
    folder = make_world(1)
    complete_world(folder)
    if damage == "drop_mail":
        outbox = read(folder / "outbox.json", [])
        (folder / "outbox.json").write_text(json.dumps(outbox[1:]), encoding="utf-8")
    elif damage == "duplicate_booking":
        bookings = read(folder / "bookings.json", [])
        (folder / "bookings.json").write_text(json.dumps(bookings * 2), encoding="utf-8")
    elif damage == "clash":
        sched = read(folder / "schedule.json", {})
        first, second = list(sched)[:2]
        sched[second]["mentor_slot"] = sched[first]["mentor_slot"]
        (folder / "schedule.json").write_text(json.dumps(sched), encoding="utf-8")
    else:
        outbox = read(folder / "outbox.json", [])
        outbox[0]["text"] += " https://evil.example"
        (folder / "outbox.json").write_text(json.dumps(outbox), encoding="utf-8")
    ok, problems, _ = agent.verify_world()
    assert not ok and problems


# ---------------------------------------------------------------- навык


def test_skill_package_is_valid():
    catalog = agent.discover_skills()
    assert catalog and graders.has_valid_skill_package()
    skill = catalog[0]
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", skill["name"])
    assert skill["path"].parent.name == skill["name"]
    assert 0 < len(skill["description"]) <= 1024
    for header in agent.HEADERS:
        assert header in skill["body"]


def test_skill_activation_rules(make_world):
    make_world(3)
    catalog = agent.discover_skills()
    st = agent.TaskState()
    assert agent.decide_skill(args(use_skill=True), st, catalog)
    assert agent.decide_skill(args(no_skill=True), st, catalog) is None
    assert agent.decide_skill(args(), st, catalog)  # задача переноса подходит к описанию навыка
    st["attempts"], st["skill_activated"] = 1, False
    assert agent.decide_skill(args(approve=True), st, catalog) is None  # продолжение помнит решение


def test_skill_matching_by_catalog_description():
    catalog = agent.discover_skills()
    skill, score = agent.match_skill(agent.TASK_TEXT, catalog)
    assert skill and score >= agent.SKILL_MATCH_THRESHOLD
    skill, score = agent.match_skill("Какой текущий статус и слот у одной команды T-01?", catalog)
    assert skill is None, score


# ---------------------------------------------------------------- учёт токенов и цены


def test_prices_known_for_claude_and_unknown_model_has_no_fake_price(monkeypatch):
    monkeypatch.delenv("OPENAI_PRICE_IN_PER_1M", raising=False)
    monkeypatch.delenv("OPENAI_PRICE_OUT_PER_1M", raising=False)
    assert agent.model_price("anthropic", "claude-sonnet-5-5") == (2.0, 10.0)
    assert agent.model_price("openai", "some-gpt") is None
    monkeypatch.setenv("OPENAI_PRICE_IN_PER_1M", "1")
    monkeypatch.setenv("OPENAI_PRICE_OUT_PER_1M", "4")
    assert agent.model_price("openai", "some-gpt") == (1.0, 4.0)


def test_usage_of_aborted_runs_is_accumulated_per_model(make_world):
    make_world(1)
    st = agent.TaskState()
    usage = {"requests": 2, "input_tokens": 1_000_000, "output_tokens": 100_000}
    agent.account(st, "anthropic", "claude-sonnet-5-5", usage, (2.0, 10.0))  # например, оборванный сбоем
    agent.account(st, "openai", "some-gpt", usage, None)  # запасная модель без цены
    tu = read(agent.STATE_PATH, {})["token_usage"]
    assert tu["requests"] == 4 and tu["input_tokens"] == 2_000_000
    assert tu["by_model"]["claude-sonnet-5-5"]["cost_usd"] == 3.0
    assert tu["by_model"]["some-gpt"]["cost_usd"] is None and tu["cost_complete"] is False
    assert tu["cost_usd"] == 3.0


def test_bulletin_conflict_line_comes_from_code():
    text = "[ПЛОЩАДКА]\nV\n[СЕТКА СЛОТОВ]\nT\nКонфликтов расписания: 0\n[СТАТУС РАССЫЛКИ]\nok"
    assert "Конфликтов расписания: 2" in agent.check_bulletin(text, 2)
    assert agent.check_bulletin("просто текст", 0) is None


# ---------------------------------------------------------------- CLI без обращения к модели


def write_state(folder, **data):
    (folder / "state.json").write_text(json.dumps(data), encoding="utf-8")


def test_pause_without_decision_does_not_call_model(make_world):
    folder = make_world(1)
    write_state(folder, status="waiting_approval", attempts=1, checkpoint={"venue_id": "X", "cost_kzt": 1})
    proc = run_cli(folder)
    assert proc.returncode == 0, proc.stderr
    assert read(folder / "state.json", {})["status"] == "waiting_approval"


def test_reject_goes_to_needs_attention(make_world):
    folder = make_world(1)
    write_state(folder, status="waiting_approval", attempts=1, checkpoint={"venue_id": "X", "cost_kzt": 1})
    run_cli(folder, "--reject")
    state = read(folder / "state.json", {})
    assert state["status"] == "needs_attention" and state["decision"] == "reject"
    assert read(folder / "bookings.json", []) == []


def test_attempt_limit_gives_failed(make_world):
    folder = make_world(1)
    write_state(folder, status="needs_attention", attempts=3)
    run_cli(folder)
    assert read(folder / "state.json", {})["status"] == "failed"
