"""Worker-facing HTTP API — prompt dispensing and unsigned commit intake."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator

from reliquary.constants import M_ROLLOUTS

if TYPE_CHECKING:
    from reliquary.miner.engine import OrchestratorEngine

logger = logging.getLogger(__name__)


class UnsignedRolloutSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tokens: list[int] = Field(..., min_length=1)
    reward: FiniteFloat
    commit: dict[str, Any]
    env_name: str


class WorkerSubmitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_idx: int = Field(..., ge=0)
    window_n: int = Field(..., ge=0)
    env_name: str
    merkle_root: str = Field(..., pattern=r"^[0-9a-fA-F]{64}$")
    rollouts: list[UnsignedRolloutSubmission]

    @field_validator("rollouts")
    @classmethod
    def _rollout_count_is_m(cls, v: list) -> list:
        if len(v) != M_ROLLOUTS:
            raise ValueError(
                f"rollouts must have exactly {M_ROLLOUTS} entries, got {len(v)}"
            )
        return v


class WorkerNextResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checkpoint_repo_id: str | None = None
    checkpoint_revision: str | None = None
    checkpoint_n: int = Field(..., ge=0)
    checkpoint_hash: str = ""
    window_n: int = Field(..., ge=0)
    randomness: str
    drand_round: int = Field(default=0, ge=0)
    prompt_idx: int = Field(..., ge=0)
    env_name: str
    miner_hotkey: str
    protocol_version: int = 1


def create_worker_app(engine: "OrchestratorEngine") -> FastAPI:
    app = FastAPI(title="Reliquary Orchestrator Worker API")

    @app.get("/worker/next")
    async def worker_next() -> WorkerNextResponse:
        try:
            return await engine.assign_next_prompt()
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/worker/submit")
    async def worker_submit(body: WorkerSubmitRequest) -> dict:
        try:
            await engine.handle_worker_submit(body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"ok": True}

    return app
