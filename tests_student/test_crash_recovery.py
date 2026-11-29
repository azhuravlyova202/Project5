"""Сбой CRASH_AT в каждой точке записи во внешний мир и повторный вызов без дублей."""

import os
import subprocess
import sys

import pytest
from mcp.client.stdio import get_default_environment

import mcp_server as srv
from conftest import ROOT, approve, call, read
from test_tools import book_fitting, plan_for


def crash_call(folder, crash_at: str, code: str) -> subprocess.CompletedProcess:
    """Вызывает инструмент в отдельном процессе с урезанным окружением, как у MCP-сервера в stdio."""
    env = {**get_default_environment(), "CRASH_AT": crash_at, "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, "-c", f"import json, mcp_server; {code}"], cwd=folder, env=env,
                          capture_output=True, text=True, encoding="utf-8")


def test_crash_after_booking_then_resume_without_duplicate(make_world):
    folder = make_world(2)
    venue_id = next(v["id"] for v in call(srv.list_venues)["venues"] if v["fits_rules"])
    approve(folder, venue_id)

    proc = crash_call(folder, f"after_booking:{venue_id}", f"mcp_server.book_venue('{venue_id}')")
    assert proc.returncode == 1
    assert "[сбой]" in proc.stderr
    assert len(read(folder / "bookings.json", [])) == 1

    assert "CRASH_AT" not in os.environ
    assert call(srv.book_venue, venue_id)["status"] == "already_booked"
    assert len(read(folder / "bookings.json", [])) == 1


def test_crash_after_first_slot_then_full_plan_succeeds(make_world):
    folder = make_world(2)
    plan = plan_for(book_fitting(folder))
    first = plan[0]["team_id"]
    proc = crash_call(folder, f"after_slot:{first}", f"mcp_server.assign_slots(json.loads({repr(__import__('json').dumps(plan))}))")
    assert proc.returncode == 1 and "[сбой]" in proc.stderr
    assert list(read(folder / "schedule.json", {})) == [first]

    res = call(srv.assign_slots, plan)
    assert res["ok"], res
    assert len(read(folder / "schedule.json", {})) == len(plan)


@pytest.mark.parametrize("victim", [0, 3])
def test_crash_during_mailing_then_no_duplicate_letters(make_world, victim):
    folder = make_world(2)
    venue = book_fitting(folder)
    call(srv.assign_slots, plan_for(venue))
    target = plan_for(venue)[victim]["team_id"]

    proc = crash_call(folder, f"after_send:{target}", "mcp_server.send_schedule_notifications()")
    assert proc.returncode == 1 and "[сбой]" in proc.stderr
    sent_before = len(read(folder / "outbox.json", []))
    assert 1 <= sent_before < 8

    res = call(srv.send_schedule_notifications)
    assert len(res["already_sent"]) == sent_before
    recipients = [m["recipient"] for m in read(folder / "outbox.json", [])]
    assert len(recipients) == 8 == len(set(recipients))
