"""Orchestrator engine — prompt dispensing, signing, validator submission.

GPU/model-load/generation/commit-construction logic lives in the standalone
worker repo. This module polls the validator, hands out prompts FCFS, signs
unsigned commits from workers, and POSTs to the real validator.
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import time
from typing import TYPE_CHECKING

from reliquary.constants import (
    FORCED_SEED_PROTOCOL_VERSION,
    PROMPT_RANGE_SIZE,
)
from reliquary.miner.worker_server import WorkerNextResponse, WorkerSubmitRequest
from reliquary.protocol.signatures import sign_commit_binding, sign_envelope
from reliquary.protocol.submission import (
    BatchSubmissionRequest,
    RolloutSubmission,
    WindowState,
)
from reliquary.shared.prompt_range import window_prompt_range

if TYPE_CHECKING:
    from reliquary.environment.base import Environment

logger = logging.getLogger(__name__)


def _current_drand_round_at_send() -> int:
    from reliquary.infrastructure.chain import compute_current_drand_round
    from reliquary.infrastructure.drand import get_current_chain

    ci = get_current_chain()
    return compute_current_drand_round(time.time(), ci["genesis_time"], ci["period"])


class OrchestratorEngine:
    """Dispenses prompts to workers and submits signed batches to the validator."""

    def __init__(
        self,
        wallet,
        envs: dict[str, "Environment"],
        mix: list[tuple[str, int]],
        *,
        validator_url: str,
        runtime_fingerprint=None,
        runtime_telemetry_enabled: bool = False,
    ) -> None:
        self.wallet = wallet
        self.envs = envs
        self.mix = mix
        self.validator_url = validator_url
        self.runtime_fingerprint = runtime_fingerprint
        self.runtime_telemetry_enabled = runtime_telemetry_enabled

        self._rng = random.Random()
        self._local_hash = ""
        self._state = None
        self._assigned_window: int | None = None
        self._assigned: dict[str, set[int]] = {n: set() for n in envs}
        self._state_lock = asyncio.Lock()

    async def refresh_state(self) -> None:
        """Fetch latest validator window state."""
        import httpx

        from reliquary.miner.submitter import SubmissionError, get_window_state_v2

        async with httpx.AsyncClient(timeout=30) as client:
            self._state = await get_window_state_v2(
                self.validator_url, client=client,
            )
        if self._state.checkpoint_revision:
            self._local_hash = self._state.checkpoint_revision

        if self._assigned_window != self._state.window_n:
            self._assigned_window = self._state.window_n
            for name in self._assigned:
                self._assigned[name] = set()

    def _pick_env_and_prompt(self, randomness: str) -> tuple[str, int]:
        names = [n for n, _ in self.mix]
        weights = [w for _, w in self.mix]
        if not names:
            raise RuntimeError("empty environment mix")

        available = list(names)
        while available:
            avail_weights = [weights[names.index(n)] for n in available]
            env_name = self._rng.choices(available, weights=avail_weights)[0]
            env = self.envs[env_name]
            lo, hi = window_prompt_range(
                randomness, env_name, len(env), PROMPT_RANGE_SIZE,
            )
            assigned = self._assigned[env_name]
            for idx in range(lo, hi):
                if idx not in assigned:
                    assigned.add(idx)
                    return env_name, idx
            available.remove(env_name)

        raise RuntimeError("all prompts in window range already assigned")

    async def assign_next_prompt(self) -> WorkerNextResponse:
        async with self._state_lock:
            await self.refresh_state()
            state = self._state
            if state is None:
                raise RuntimeError("validator state unavailable")

            if state.state != WindowState.OPEN:
                raise RuntimeError(f"window not open (state={state.state})")

            randomness = state.randomness
            if not randomness:
                raise RuntimeError("window randomness not yet available")

            env_name, prompt_idx = self._pick_env_and_prompt(randomness)

            return WorkerNextResponse(
                checkpoint_repo_id=state.checkpoint_repo_id,
                checkpoint_revision=state.checkpoint_revision,
                checkpoint_n=state.checkpoint_n,
                checkpoint_hash=self._local_hash,
                window_n=state.window_n,
                randomness=randomness,
                drand_round=state.window_n,  # informational; worker does not seal
                prompt_idx=prompt_idx,
                env_name=env_name,
                miner_hotkey=self.wallet.hotkey.ss58_address,
                protocol_version=FORCED_SEED_PROTOCOL_VERSION,
            )

    async def handle_worker_submit(self, body: WorkerSubmitRequest) -> None:
        import httpx

        from reliquary.miner.submitter import SubmissionError, submit_batch_v2
        from reliquary.shared.runtime_fingerprint import bind_runtime_profile_nonce

        async with self._state_lock:
            await self.refresh_state()
            state = self._state
            if state is None:
                raise RuntimeError("validator state unavailable")
            if state.state != WindowState.OPEN:
                raise RuntimeError("window not open")
            if body.window_n != state.window_n:
                raise ValueError(
                    f"window mismatch: worker={body.window_n} validator={state.window_n}"
                )

        signed_rollouts: list[RolloutSubmission] = []
        for unsigned in body.rollouts:
            commit = dict(unsigned.commit)
            tokens = unsigned.commit.get("tokens", unsigned.tokens)
            randomness = unsigned.commit.get("beacon", {}).get("randomness", "")
            model_info = unsigned.commit.get("model", {})
            model_name = model_info.get("name", "unknown")
            layer_index = model_info.get("layer_index", -1)
            commitments = unsigned.commit.get("commitments", [])

            signature = sign_commit_binding(
                tokens, randomness, model_name, layer_index,
                commitments, self.wallet,
            )
            commit["signature"] = signature.hex()

            signed_rollouts.append(RolloutSubmission(
                tokens=unsigned.tokens,
                reward=unsigned.reward,
                commit=commit,
                env_name=unsigned.env_name,
            ))

        current_round = _current_drand_round_at_send()
        nonce = os.urandom(16).hex()
        runtime_fp = self.runtime_fingerprint
        if self.runtime_telemetry_enabled and runtime_fp is not None:
            nonce = bind_runtime_profile_nonce(nonce, runtime_fp.profile_hash)

        envelope_sig = sign_envelope(
            wallet=self.wallet,
            miner_hotkey=self.wallet.hotkey.ss58_address,
            window_start=body.window_n,
            prompt_idx=body.prompt_idx,
            merkle_root=body.merkle_root,
            checkpoint_hash=self._local_hash,
            drand_round=current_round,
            randomness=state.randomness or "",
            nonce=nonce,
        ).hex()

        request = BatchSubmissionRequest(
            miner_hotkey=self.wallet.hotkey.ss58_address,
            prompt_idx=body.prompt_idx,
            window_start=body.window_n,
            merkle_root=body.merkle_root,
            rollouts=signed_rollouts,
            checkpoint_hash=self._local_hash,
            drand_round=current_round,
            nonce=nonce,
            envelope_signature=envelope_sig,
            runtime_fingerprint=runtime_fp,
            protocol_version=FORCED_SEED_PROTOCOL_VERSION,
        )

        async with httpx.AsyncClient(timeout=60) as client:
            try:
                resp = await submit_batch_v2(
                    self.validator_url, request, client=client,
                )
                logger.info(
                    "submitted window=%d prompt=%d accepted=%s reason=%s",
                    body.window_n, body.prompt_idx, resp.accepted,
                    resp.reason.value if hasattr(resp.reason, "value") else resp.reason,
                )
            except SubmissionError as exc:
                logger.error("submit failed: %s", exc)
                raise RuntimeError(f"validator submit failed: {exc}") from exc

    async def run_validator_poll_loop(self) -> None:
        """Background task: keep validator state fresh between worker requests."""
        from reliquary.constants import POLL_INTERVAL_SECONDS
        from reliquary.miner.submitter import SubmissionError

        while True:
            try:
                await self.refresh_state()
            except SubmissionError:
                pass
            except Exception:
                logger.debug("background state refresh failed", exc_info=True)
            await asyncio.sleep(POLL_INTERVAL_SECONDS)
