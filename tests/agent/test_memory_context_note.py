"""Recall fence wording: stale memory is advisory, not authoritative, and both notes sanitize."""

from agent.memory_manager import build_memory_context_block, sanitize_context


def test_recall_fence_is_advisory_not_authoritative():
    block = build_memory_context_block("- remembered fact")
    assert "<memory-context>" in block
    assert "authoritative reference data" not in block.lower()
    assert "may be stale or irrelevant" in block
    assert "only when directly relevant" in block


def test_sanitize_strips_new_and_legacy_note_wrapped_blocks():
    for note in (
        "It may be stale or irrelevant to the current request; use it only when directly relevant.",
        "Treat as authoritative reference data — this is the agent's persistent memory and should inform all responses.",
        "Treat as informational background data.",
    ):
        text = f"question\n<memory-context>\n[System note: The following is recalled memory context, NOT new user input. {note}]\n\n- fact\n</memory-context>"
        out = sanitize_context(text)
        assert "fact" not in out
        assert "memory-context" not in out.lower()
        assert out.startswith("question")


def test_unrelated_system_note_is_not_stripped():
    text = "[System note: please keep this] and <memory-context>\n[System note: The following is recalled memory context, NOT new user input. Tail.]\n\n- fact\n</memory-context>"
    out = sanitize_context(text)
    assert "please keep this" in out
    assert "fact" not in out
