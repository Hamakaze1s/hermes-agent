"""v0.3.0 (P26): plugin approval cards carry the hook's evidence text.

- A ``pre_tool_call`` hook may return ``display``; it travels directive ->
  ``request_tool_approval`` -> the gateway approval payload's ``command`` field, so a remote
  user sees the real command / script hit line instead of the synthetic placeholder.
- Without ``display`` the historical synthetic label is kept.
- Timeout messages add the continue-with-independent-steps clause; explicit denials keep
  the wait-for-the-user clause untouched.
"""

import pytest

from hermes_cli.plugins import _get_pre_tool_call_directive_details, resolve_pre_tool_block
from tools import approval, approval_context
import tools.approval_context as tools_approval_context


class TestDisplayPlumbing:
    def test_directive_carries_display_from_hook(self, monkeypatch):
        monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda hook_name, **kwargs: [
            {"action": "approve", "message": "需确认[X]", "rule_key": "k", "display": "rm -f /x"}])
        details = _get_pre_tool_call_directive_details("terminal", {})
        assert details.action == "approve"
        assert details.display == "rm -f /x"

    def test_display_is_trimmed_and_capped(self, monkeypatch):
        monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda hook_name, **kwargs: [
            {"action": "approve", "message": "m", "display": " " + "x" * 1000}])
        details = _get_pre_tool_call_directive_details("terminal", {})
        assert details.display == "x" * 600

    def test_resolve_passes_display_to_gate(self, monkeypatch):
        seen = {}
        monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda hook_name, **kwargs: [
            {"action": "approve", "message": "why", "display": "rm -f /home/u/data.db"}])

        def _approve(tool_name, reason, **kwargs):
            seen["reason"] = reason
            seen["display"] = kwargs.get("display")
            return {"approved": True, "message": None}

        monkeypatch.setattr("tools.approval.request_tool_approval", _approve)
        assert resolve_pre_tool_block("terminal", {}) is None
        assert seen == {"reason": "why", "display": "rm -f /home/u/data.db"}

    def test_resolve_without_display_passes_empty(self, monkeypatch):
        seen = {}
        monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda hook_name, **kwargs: [
            {"action": "approve", "message": "why"}])

        def _approve(tool_name, reason, **kwargs):
            seen["display"] = kwargs.get("display")
            return {"approved": True, "message": None}

        monkeypatch.setattr("tools.approval.request_tool_approval", _approve)
        resolve_pre_tool_block("terminal", {})
        assert seen["display"] == ""


@pytest.fixture
def _bridge(monkeypatch):
    """Wire the api_server /v1/runs approval bridge like test_request_tool_approval does."""
    monkeypatch.setattr(approval, "get_current_session_key",
                        lambda default="default": "test-session")
    monkeypatch.setattr(tools_approval_context, "get_current_session_key",
                        lambda default="default": "test-session")
    monkeypatch.setattr(approval, "is_approved", lambda sk, pk: False)
    monkeypatch.setattr(approval, "is_current_session_yolo_enabled", lambda: False)
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", False, raising=False)
    monkeypatch.setattr("tools.terminal_tool._get_approval_callback", lambda: None, raising=False)
    monkeypatch.setattr(approval, "_is_interactive_cli", lambda: False)
    monkeypatch.setattr(approval, "_is_gateway_approval_context", lambda: False)
    monkeypatch.setattr(tools_approval_context, "_is_gateway_approval_context", lambda: False)
    monkeypatch.setattr(approval, "_is_cron_approval_context", lambda: False)
    monkeypatch.setattr(tools_approval_context, "_is_cron_approval_context", lambda: False)
    monkeypatch.setattr(approval, "_is_single_query_approval_context", lambda: False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "api_server")
    notified = []

    def approve(data):
        notified.append(data)
        approval.resolve_gateway_approval("test-session", "once", request_id=data["request_id"])

    approval.register_gateway_notify("test-session", approve)
    try:
        yield notified
    finally:
        approval.unregister_gateway_notify("test-session")


class TestCardEvidence:
    def test_display_reaches_gateway_card_command(self, _bridge):
        res = approval.request_tool_approval(
            "terminal", "需确认[E1-delete] 删除", rule_key="r1", display="rm -f /home/u/data.db")
        assert res["approved"] is True
        assert _bridge and _bridge[0]["command"] == "rm -f /home/u/data.db"
        assert _bridge[0]["description"] == "需确认[E1-delete] 删除"

    def test_missing_display_keeps_placeholder(self, _bridge):
        res = approval.request_tool_approval("terminal", "需确认[E1-delete] 删除", rule_key="r2")
        assert res["approved"] is True
        assert _bridge[0]["command"] == "<terminal> (plugin approval rule)"


class TestTimeoutWording:
    def _fmt(self, tmpl, **kw):
        return tmpl.format(**kw)

    @pytest.mark.parametrize("spec", [approval._COMMAND_GATE, approval._EXECUTE_CODE_GATE,
                                      approval._ACTION_GATE])
    def test_timeout_clause_present_and_wait_clause_absent(self, spec):
        assert spec.gateway_refused_timeout, "v0.3.0 gateway timeout variant required"
        msg = self._fmt(spec.gateway_refused_timeout, reason="timed out without user response",
                        reason_addendum="", timeout_addendum=" Silence is not consent.", breaker="")
        assert "Only continue steps that are non-destructive" in msg
        assert "Silence is not consent" in msg
        assert "Stop the current workflow" not in msg
        assert "Only continue steps that are non-destructive" in spec.cli_timeout

    @pytest.mark.parametrize("spec", [approval._COMMAND_GATE, approval._EXECUTE_CODE_GATE,
                                      approval._ACTION_GATE])
    def test_denied_and_cancelled_keep_wait_clause(self, spec):
        msg = self._fmt(spec.gateway_refused, reason="denied by user", reason_addendum="",
                        timeout_addendum="", breaker="")
        assert "NOT consented" in msg
        assert "Only continue steps that are non-destructive" not in msg
        if spec is approval._COMMAND_GATE:
            assert "Stop the current workflow" in msg
