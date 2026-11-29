"""Regression: a cached agent keeps a live persistence handle across turns.

Bug: ``_session_db_is_open`` read the SessionDB-private ``_conn`` attribute. The
core ``persistence_assembly.Persistence`` handle does not forward ``_conn``, so a
*live* handle counted as closed. Reusing the cached agent then closed that handle
while ``agent.persistence`` still referenced it, and the next turn failed with
``RuntimeError: persistence handle used after close``.

These tests use real core handles on a temporary home (never the live profile).
They skip when the hermes-agent core cannot be imported.
"""

from __future__ import annotations

from pathlib import Path

import pytest


class _Agent:
    """Minimal stand-in for the attributes the reuse path touches."""

    def __init__(self, db, persistence=None):
        self._session_db = db
        self.persistence = persistence
        self.stream_delta_callback = None
        self.tool_progress_callback = None
        self._api_call_count = 0
        self._interrupted = False
        self._interrupt_message = None


def _import_helpers():
    try:
        from api.streaming import (  # type: ignore
            _adopt_session_db_for_cached_agent,
            _session_db_is_open,
        )
    except Exception as exc:  # pragma: no cover - CI without full deps
        pytest.skip(f"api.streaming helpers not importable: {exc}")
    return _session_db_is_open, _adopt_session_db_for_cached_agent


def _import_core():
    try:
        from persistence_assembly import open_persistence, profile_scope  # type: ignore
    except Exception as exc:  # pragma: no cover - agent core not on path
        pytest.skip(f"hermes-agent persistence_assembly not importable: {exc}")
    return open_persistence, profile_scope


def _import_session_db():
    try:
        from hermes_state import SessionDB  # type: ignore
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"hermes_state not importable: {exc}")
    return SessionDB


def _new_state_db(tmp_path: Path) -> Path:
    """A per-request SessionDB opens a profile's state.db, so use a temp profile home."""
    home = tmp_path / "turn2-home"
    home.mkdir(parents=True, exist_ok=True)
    return home / "state.db"


def test_live_persistence_handle_is_reported_open(tmp_path: Path):
    is_open, _ = _import_helpers()
    open_persistence, profile_scope = _import_core()
    handle = open_persistence(profile_scope(home=tmp_path / "home"), eager=True)
    try:
        assert is_open(handle) is True, "a live Persistence handle must not count as closed"
    finally:
        handle.close()
    assert is_open(handle) is False, "a closed Persistence handle must count as closed"


def test_core_session_db_open_state_follows_close(tmp_path: Path):
    is_open, _ = _import_helpers()
    SessionDB = _import_session_db()
    db = SessionDB(db_path=_new_state_db(tmp_path))
    assert is_open(db) is True
    db.close()
    assert is_open(db) is False


def test_cached_agent_reuse_keeps_live_persistence_handle(tmp_path: Path):
    """Turn 2 on a cached agent must not close the handle agent.persistence holds."""
    from agent.agent_init_session import agent_interface  # type: ignore

    is_open, adopt = _import_helpers()
    open_persistence, profile_scope = _import_core()
    SessionDB = _import_session_db()

    handle = open_persistence(profile_scope(home=tmp_path / "home"), eager=True)
    agent = _Agent(handle, persistence=handle)
    new_db = SessionDB(db_path=_new_state_db(tmp_path))
    try:
        adopted = adopt(agent, new_db)

        assert adopted is handle, "the live handle must be kept, not replaced"
        assert agent._session_db is handle
        assert agent.persistence is handle
        assert not is_open(new_db), "the unused new SessionDB must be closed"

        # Turn 2 writes through the agent's storage interface: it must still work.
        assert agent_interface(agent) is handle
        assert agent_interface(agent).coordination is not None
        handle.capabilities  # raises RuntimeError if the handle were closed
    finally:
        handle.close()


def test_replacing_closed_handle_drops_stale_persistence_reference(tmp_path: Path):
    """When the old handle is dead, the adopted SessionDB must not leave
    agent.persistence pointing at the closed handle."""
    from agent.agent_init_session import agent_interface  # type: ignore

    _, adopt = _import_helpers()
    open_persistence, profile_scope = _import_core()
    SessionDB = _import_session_db()

    dead = open_persistence(profile_scope(home=tmp_path / "home"), eager=True)
    dead.close()
    agent = _Agent(dead, persistence=dead)
    new_db = SessionDB(db_path=_new_state_db(tmp_path))
    try:
        adopted = adopt(agent, new_db)

        assert adopted is new_db
        assert agent._session_db is new_db
        assert agent.persistence is not dead, "agent must not keep the closed handle"
        assert agent_interface(agent) is None or agent_interface(agent) is not dead
    finally:
        new_db.close()
