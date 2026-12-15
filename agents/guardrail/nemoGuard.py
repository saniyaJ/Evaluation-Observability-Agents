"""
NemoGuard
---------
Wraps NVIDIA NeMo Guardrails (config in guardrails_config/) for the support graph.

    guard = NemoGuard()
    verdict = guard.input_check(customer_message)   # before the router
    verdict = guard.output_check(agent_reply)       # before the customer sees it

A GuardVerdict has:
    status  "passed"    nothing found
            "modified"  the text was changed (PII masked); use verdict.text
            "blocked"   a rail refused it; verdict.rail says which one
    text    the text to use from now on (same as the input when passed or blocked)

Input rails  (guardrails_config/config.yml): jailbreak patterns, jailbreak LLM check,
             topic check, content safety, PII detect.
Output rails: PII mask, self check output (out-of-context / unsafe reply).

NeMo is async. This class runs it on ONE background event loop and waits for the result,
so it is safe to call from many threads (the FastAPI endpoints are sync and run in threads).

Failures (OpenAI down, bad config...):
    input  -> falls back to the local regex jailbreak patterns only, then allows
    output -> blocked (the graph then holds the reply back and opens a ticket)
"""
import asyncio
import importlib.util
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path

from nemoguardrails import LLMRails, RailsConfig
from nemoguardrails.rails.llm.options import RailStatus, RailType

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent / "guardrails_config"
CHECK_TIMEOUT_SECONDS = 30

# rail name -> short label for logs and tickets
RAIL_LABELS = {
    "jailbreak pattern check": "jailbreak (pattern)",
    "self check input": "jailbreak (LLM)",
    "topic safety check input": "out of context",
    "content safety check input": "unsafe content",
    "detect sensitive data on input": "PII in message",
    "mask sensitive data on input": "PII in message",
    "mask sensitive data on output": "PII in reply",
    "self check output": "out-of-context or unsafe reply",
}


def _label(rail: str | None) -> str:
    if not rail:
        return "unknown"
    for name, label in RAIL_LABELS.items():
        if rail.startswith(name):
            return label
    return rail


@dataclass
class GuardVerdict:
    status: str                 # "passed" | "modified" | "blocked"
    text: str                   # text to use from now on
    rail: str | None = None     # which rail blocked it
    reason: str = ""            # human-readable, for logs and tickets (never shown to the customer)

    @property
    def blocked(self) -> bool:
        return self.status == "blocked"

    @property
    def modified(self) -> bool:
        return self.status == "modified"

    def summary(self) -> dict:
        return {"status": self.status, "rail": self.rail, "reason": self.reason}


class NemoGuard:
    def __init__(self, config_path: str | Path = DEFAULT_CONFIG_DIR, rails: LLMRails | None = None):
        """`rails` can be passed in (tests do this); otherwise it is built from `config_path`."""
        self.rails = rails or LLMRails(RailsConfig.from_path(str(config_path)))
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="nemo-guard-loop", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------ public
    def input_check(self, text: str) -> GuardVerdict:
        try:
            return self._run(text, "user", RailType.INPUT)
        except Exception:
            logger.exception("NeMo input check failed; using the local jailbreak patterns only")
            return self._input_fallback(text)

    def output_check(self, text: str) -> GuardVerdict:
        try:
            return self._run(text, "assistant", RailType.OUTPUT)
        except Exception as exc:
            logger.exception("NeMo output check failed; holding the reply back")
            return GuardVerdict("blocked", text, rail="guard error", reason=f"output guard unavailable: {exc}")

    # ------------------------------------------------------------ internals
    def _run(self, text: str, role: str, rail_type: RailType) -> GuardVerdict:
        future = asyncio.run_coroutine_threadsafe(
            self.rails.check_async([{"role": role, "content": text}], rail_types=[rail_type]),
            self._loop,
        )
        result = future.result(timeout=CHECK_TIMEOUT_SECONDS)
        if result.status == RailStatus.BLOCKED:
            return GuardVerdict("blocked", text, rail=result.rail, reason=_label(result.rail))
        if result.status == RailStatus.MODIFIED:
            return GuardVerdict("modified", result.content, reason="PII masked")
        return GuardVerdict("passed", text)

    @staticmethod
    def _input_fallback(text: str) -> GuardVerdict:
        # guardrails_config/ is not a package, so load actions.py by path
        spec = importlib.util.spec_from_file_location("guardrails_actions", DEFAULT_CONFIG_DIR / "actions.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if module.matches_jailbreak(text):
            return GuardVerdict("blocked", text, rail="jailbreak pattern check", reason="jailbreak (pattern)")
        return GuardVerdict("passed", text, reason="guard unavailable, pattern check only")