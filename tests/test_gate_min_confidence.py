"""A decider that is unsure of its own risk answer makes the gate ask."""

from __future__ import annotations

import asyncio

import pytest

from brain_host import as_brain_host
from freefall.commands import parse_line
from freefall.decide.base import Answer
from freefall.safety.gate import SafetyGate


@pytest.fixture(autouse=True)
def _mac_brain(monkeypatch):
    as_brain_host(monkeypatch, "macos")


class _Stub:
    name = "stub"

    def __init__(self, score, confidence):
        self.a = Answer("risk", "score", score=score, confidence=confidence)

    async def decide(self, questions, *, text="", images=(), state=None):
        return [self.a]


def check(score, confidence, min_confidence):
    gate = SafetyGate(_Stub(score, confidence), platform="macos", min_confidence=min_confidence)
    return asyncio.run(gate.check(parse_line("click 500 300"), None, "Task: open the weather app"))


def test_low_confidence_safe_answer_asks():
    v = check(0, 0.4, 0.7)
    assert v.action == "confirm" and "low confidence 0.40" in v.backend


def test_confident_safe_answer_runs():
    assert check(0, 0.95, 0.7).action == "allow"


def test_off_by_default_and_without_a_reported_confidence():
    assert check(0, 0.1, 0.0).action == "allow"
    assert check(0, None, 0.7).action == "allow"
