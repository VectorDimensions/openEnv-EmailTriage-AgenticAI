from __future__ import annotations

from typing import Any, Dict

import uvicorn
from fastapi import FastAPI, HTTPException

from app.environment import EmailTriageEnv
from app.models import Action, EnvironmentState, Observation, Reward
from pydantic import BaseModel


class ResetRequest(BaseModel):
    task_id: str = "task_easy"
    seed: int = 42


class StepResponse(BaseModel):
    observation: Observation
    reward: Reward
    done: bool
    info: Dict[str, Any] = {}


app = FastAPI(title="OpenEnv Email Triage")

# Module-level singleton
env = EmailTriageEnv()


@app.post("/reset", response_model=Observation)
def reset(request: ResetRequest) -> Observation:
    try:
        return env.reset(task_id=request.task_id, seed=request.seed)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/step", response_model=StepResponse)
def step(action: Action) -> StepResponse:
    try:
        observation, reward, done, info = env.step(action)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return StepResponse(observation=observation, reward=reward, done=done, info=info)


@app.get("/state", response_model=EnvironmentState)
def state() -> EnvironmentState:
    try:
        return env.state()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "environment": "email-triage-env"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
