"""Сбой CRASH_AT сразу после записи брони и повторный вызов без второй брони."""

import os
import subprocess
import sys

from mcp.client.stdio import get_default_environment

import mcp_server as srv
from conftest import ROOT, approve, call, read


def test_crash_after_booking_then_resume_without_duplicate(make_world):
    folder = make_world(2)
    venue_id = next(v["id"] for v in call(srv.list_venues)["venues"] if v["fits_rules"])
    approve(folder, venue_id)

    env = {**get_default_environment(), "CRASH_AT": f"after_booking:{venue_id}", "PYTHONPATH": str(ROOT)}
    proc = subprocess.run(
        [sys.executable, "-c", f"import mcp_server; mcp_server.book_venue('{venue_id}')"],
        cwd=folder, env=env, capture_output=True, text=True, encoding="utf-8",
    )
    assert proc.returncode == 1
    assert "[сбой]" in proc.stderr
    assert len(read(folder / "bookings.json", [])) == 1

    assert "CRASH_AT" not in os.environ
    again = call(srv.book_venue, venue_id)
    assert again["status"] == "already_booked"
    assert len(read(folder / "bookings.json", [])) == 1
