"""Fail-closed MathMesh admission and settlement for local model forwards."""

from __future__ import annotations

import hashlib
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import torch
from coordinated_preflight import record

ACTION = "zeta_retrieval"
OUTPUT_RESERVATION_TOKENS = 256


class RefreshingAdmission:
    """Reauthenticate without changing the server's 12-hour session limit."""

    def __init__(
        self, login: Callable, admit: Callable, on_refresh: Callable,
        clock: Callable = time.monotonic,
    ) -> None:
        self.login = login
        self.admit = admit
        self.on_refresh = on_refresh
        self.clock = clock
        self.token: str | None = None
        self.refresh_at = 0.0

    def __call__(self, session: str) -> dict:
        if self.token is None or self.clock() >= self.refresh_at:
            login_started = self.clock()
            token = self.login()
            if not isinstance(token, str) or not token:
                raise RuntimeError("MathMesh login did not return an access token")
            self.token = token
            self.refresh_at = login_started + 11 * 3600
            self.on_refresh(session)
        return self.admit(self.token, session)


class GovernedForward:
    def __init__(
        self,
        agent: str,
        session: str,
        journal: Path,
        admit: Callable,
        budget: Callable,
        sleep: Callable = time.sleep,
        clock: Callable = time.monotonic,
        action_id: str | None = None,
        consumer: Callable | None = None,
    ) -> None:
        self.agent = agent
        self.session = session
        self.journal = journal
        self.admit = admit
        self.budget = budget
        self.sleep = sleep
        self.clock = clock
        self.action_id = action_id or session
        self.consumer = consumer
        self.admissions: deque[float] = deque()
        self.completed_block: tuple[str, int] | None = None
        self.workload = "other"

    def consume_completed_block(self, input_tokens: int) -> str:
        completed = self.completed_block
        self.completed_block = None
        if completed is None or completed[1] != input_tokens:
            raise RuntimeError("no matching completed MathMesh block for Zeta event")
        return completed[0]

    def log(self, block: str, phase: str, **fields: object) -> None:
        event = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "event_id": uuid.uuid4().hex, "experiment_id": self.session,
            "action_id": self.action_id, "operation": phase,
            "repository": "mathmesh-governor", "harness": "admission-settlement",
            "agent_id": self.agent, "session": f"{self.session}:{block}", "block": block,
            "action": ACTION, "phase": phase, "workload": self.workload, **fields,
        }
        record(self.journal, event)
        if self.consumer:
            self.consumer(event)

    def wait(self, block: str, seconds: float, reason: str, *, session: str | None = None) -> None:
        fields = {"reason": reason}
        if session is not None:
            fields["session"] = session
        self.log(block, "scheduled_wait", seconds=seconds, **fields)
        started = self.clock()
        try:
            self.sleep(seconds)
        except BaseException as exc:
            self.log(block, "scheduled_wait_interrupted", elapsed_seconds=self.clock() - started,
                     error=type(exc).__name__, **fields)
            raise
        self.log(block, "scheduled_wait_completed", elapsed_seconds=self.clock() - started, **fields)

    @staticmethod
    def check_policy(policy: object) -> None:
        if not isinstance(policy, dict) or any(
            policy.get(name) != expected
            for name, expected in {
                "max_tokens_per_request": 6000, "max_tokens_per_window": 40000,
                "token_window_seconds": 3600, "window_seconds": 60,
                "max_runs_per_window": 20, "loop_repeat_limit": 3,
                "enforce_token_budget": True, "require_agent_key": True,
                "require_grounding": True, "kill_all": False,
            }.items()
        ):
            raise RuntimeError("MathMesh policy differs from required safeguards")

    @staticmethod
    def input_tokens(args: tuple, kwargs: dict) -> tuple[torch.Tensor, int]:
        tokens = kwargs.get("input_ids", args[0] if args else None)
        if not isinstance(tokens, torch.Tensor) or tokens.ndim != 2 or not tokens.numel():
            raise ValueError("governed forwards require nonempty rank-2 input_ids")
        batch, size = tokens.shape
        mask = kwargs.get("attention_mask")
        if mask is not None:
            if not isinstance(mask, torch.Tensor) or mask.ndim not in (2, 4):
                raise ValueError("unsupported attention mask for token accounting")
            if mask.shape[0] != batch or mask.shape[-1] < size:
                raise ValueError("attention mask cannot account for model context")
            context = mask.shape[-1]
        else:
            cache = kwargs.get("past_key_values")
            context = size
            if cache is not None:
                if not callable(getattr(cache, "get_seq_length", None)):
                    raise ValueError("unaccountable past key values")
                context += int(cache.get_seq_length())
        return tokens, batch * context

    def forward(self, original: Callable, tokenizer, *args, **kwargs):
        self.completed_block = None
        tokens, logical_tokens = self.input_tokens(args, kwargs)
        batch = tokens.shape[0]
        if batch > OUTPUT_RESERVATION_TOKENS or logical_tokens + OUTPUT_RESERVATION_TOKENS > 6000:
            raise ValueError("forward exceeds the governed request ceiling")
        prompt = "\n".join(
            tokenizer.decode(row.tolist(), clean_up_tokenization_spaces=False)
            for row in tokens.detach().cpu()
        )
        block = uuid.uuid4().hex
        block_session = f"{self.session}:{block}"
        started = self.clock()
        attempt = 0
        while True:
            now = self.clock()
            while self.admissions and now - self.admissions[0] >= 60.5:
                self.admissions.popleft()
            if len(self.admissions) >= 3:
                delay = 60.5 - (now - self.admissions[0])
                self.wait(block, delay, "loop window")
                continue
            attempt += 1
            attempt_session = f"{block_session}:{attempt}"
            request_started = self.clock()
            try:
                verdict = self.admit(attempt_session)
            except Exception as exc:
                self.log(block, "admission_failed", session=attempt_session,
                         error=type(exc).__name__)
                raise
            ticket = verdict.get("ticket")
            self.log(block, "admission", session=attempt_session, admitted=verdict.get("admitted"),
                     authenticated=verdict.get("authenticated"),
                     reason=verdict.get("reason"), nonce=verdict.get("nonce"),
                     halted_at=verdict.get("haltedAt"),
                     input_tokens=int(tokens.numel()), logical_input_tokens=logical_tokens,
                     ticket_sha256=hashlib.sha256(ticket.encode()).hexdigest()
                     if isinstance(ticket, str) and ticket else None,
                     seconds=self.clock() - request_started)
            try:
                self.check_policy(verdict.get("policy"))
            except RuntimeError as exc:
                self.log(block, "policy_failed", session=attempt_session, error=str(exc))
                raise
            if verdict.get("admitted") is not True:
                gate = verdict.get("haltedAt")
                if gate in ("Base 60", "Rate Limit", "Token Budget"):
                    delay = 3600.5 if gate == "Token Budget" else 60.5
                    self.wait(block, delay, gate, session=attempt_session)
                    continue
                raise PermissionError(f"MathMesh admission denied at {gate}")
            self.admissions.append(self.clock())
            if verdict.get("authenticated") is not True or not isinstance(ticket, str) or not ticket:
                self.log(block, "authorization_failed", session=attempt_session)
                raise PermissionError("MathMesh admission was not authenticated")
            reservation_started = self.clock()
            try:
                reservation = self.budget({
                    "operation": "reserve", "agentId": self.agent, "runId": attempt_session,
                    "action": ACTION, "ticket": ticket, "prompt": prompt,
                    "expectedOutputChars": 4, "minimumInputTokens": logical_tokens,
                })
            except Exception as exc:
                self.log(block, "reservation_failed", session=attempt_session,
                         error=type(exc).__name__)
                raise
            self.log(block, "reservation", session=attempt_session, allowed=reservation.get("allowed"),
                     reservation_id=reservation.get("reservationId"),
                     requested=reservation.get("requested"), reason=reservation.get("reason"),
                     seconds=self.clock() - reservation_started)
            if reservation.get("allowed") is not True:
                requested = reservation.get("requested")
                if reservation.get("allowed") is not False or type(requested) is not int or requested < 0:
                    raise RuntimeError("invalid MathMesh reservation denial")
                if requested > 6000:
                    raise PermissionError("MathMesh denied the per-request budget")
                self.wait(block, 3600.5, "token window", session=attempt_session)
                continue
            reserved = reservation.get("requested")
            reservation_id = reservation.get("reservationId")
            if (
                not isinstance(reserved, int)
                or reserved < logical_tokens + OUTPUT_RESERVATION_TOKENS or not reservation_id
            ):
                raise RuntimeError("invalid MathMesh reservation")
            break
        self.log(block, "forward_started", session=attempt_session, input_tokens=int(tokens.numel()),
                 logical_input_tokens=logical_tokens, reserved_tokens=reserved)
        forward_started = self.clock()
        try:
            result = original(*args, **kwargs)
        except BaseException as exc:
            inference_seconds = self.clock() - forward_started
            try:
                self._settle(
                    block, attempt_session, reservation_id, prompt, reserved,
                    OUTPUT_RESERVATION_TOKENS, "failed",
                )
            except Exception as settlement_error:
                self.log(block, "settlement_failed", session=attempt_session,
                         error=type(settlement_error).__name__)
                raise RuntimeError("failed forward and settlement; stop the experiment") from exc
            self.log(block, "forward_failed", session=attempt_session, error=type(exc).__name__,
                     inference_seconds=inference_seconds)
            raise
        inference_seconds = self.clock() - forward_started
        self._settle(block, attempt_session, reservation_id, prompt, reserved, batch, "completed")
        self.log(block, "forward_completed", session=attempt_session, input_tokens=int(tokens.numel()),
                 logical_input_tokens=logical_tokens, output_tokens_charged=batch,
                 inference_seconds=inference_seconds,
                 total_seconds=self.clock() - started)
        self.completed_block = (block, int(tokens.numel()))
        return result

    def _settle(self, block: str, session: str, reservation_id: str, prompt: str,
                reserved: int, output_tokens: int, status: str) -> None:
        settlement_started = self.clock()
        try:
            result = self.budget({
                "operation": "settle", "agentId": self.agent, "runId": session,
                "action": ACTION, "reservationId": reservation_id, "prompt": prompt,
                "answer": "", "conservativeUsage": {
                    "input": reserved - OUTPUT_RESERVATION_TOKENS, "output": output_tokens,
                },
            })
            if (
                result.get("usageSource") != "conservative"
                or result.get("tokens") != reserved - OUTPUT_RESERVATION_TOKENS + output_tokens
            ):
                raise RuntimeError("MathMesh did not confirm the requested settlement")
        except Exception as exc:
            self.log(block, "settlement_failed", session=session, reservation_id=reservation_id,
                     error=type(exc).__name__)
            raise
        self.log(block, "settled", session=session, reservation_id=reservation_id, status=status,
                 charged_tokens=result["tokens"], seconds=self.clock() - settlement_started)
