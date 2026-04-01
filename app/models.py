from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class EmailItem(BaseModel):
    id: str
    subject: str
    sender: str
    body: str
    timestamp: str          # ISO-8601, e.g. "2024-03-15T14:35:00Z"
    priority_hint: str      # 'low' | 'normal' | 'high' | 'urgent'
    thread_id: Optional[str] = None


class Observation(BaseModel):
    task_id: str
    goal: str
    inbox: List[EmailItem]
    processed_count: int
    total_count: int
    step_number: int
    last_action_result: Optional[str] = None
    last_action_error: Optional[str] = None
    context: Dict[str, Any] = {}


class Action(BaseModel):
    action_type: str
    email_id: Optional[str] = None
    category: Optional[str] = None
    reply_body: Optional[str] = None
    escalate_to: Optional[str] = None
    archive: Optional[bool] = None
    snooze_hours: Optional[int] = None


class Reward(BaseModel):
    value: float            # Clipped to [-1.0, +1.0]
    components: Dict[str, float]
    cumulative: float


class EnvironmentState(BaseModel):
    task_id: str
    step: int
    done: bool
    score: float
    inbox_size: int
    processed: int
    action_history: List[Dict[str, Any]]
    seed: int
