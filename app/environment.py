from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.models import Action, EnvironmentState, Observation, EmailItem
from app.reward import RewardCalculator
from app.tasks import TASK_REGISTRY

MAX_STEPS = 30
VALID_CATEGORIES = {"spam", "urgent", "info", "action_needed", "newsletter"}
VALID_ACTION_TYPES = {
    "classify", "bulk_classify", "reply", "request_info",
    "escalate", "archive", "snooze", "noop",
}

_DATA_PATH = Path(__file__).parent / "data" / "emails.json"


def _load_emails() -> List[Dict[str, Any]]:
    with open(_DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or len(data) == 0:
        raise ValueError("emails.json must be a non-empty list")
    return data


# Load at module import time (fail-fast)
_ALL_EMAILS: List[Dict[str, Any]] = _load_emails()


def _strip_ground_truth(email: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of the email dict without the ground_truth key."""
    return {k: v for k, v in email.items() if k != "ground_truth"}


class EmailTriageEnv:
    """OpenEnv-compliant email triage environment."""

    def __init__(self) -> None:
        self._state: Optional[Dict[str, Any]] = None
        self._ground_truth: Dict[str, Dict[str, Any]] = {}
        self._task = None
        self._reward_calc: Optional[RewardCalculator] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self, task_id: str = "task_easy", seed: int = 42) -> Observation:
        """Initialise a new episode and return the first Observation."""
        if task_id not in TASK_REGISTRY:
            raise ValueError(f"Unknown task_id: {task_id!r}")

        task = TASK_REGISTRY[task_id]
        email_count = task.email_count

        if len(_ALL_EMAILS) < email_count:
            raise ValueError(
                f"Dataset has {len(_ALL_EMAILS)} emails but task requires {email_count}"
            )

        rng = random.Random(seed)
        sampled = rng.sample(_ALL_EMAILS, email_count)

        # Build ground-truth map (never exposed in API)
        self._ground_truth = {e["id"]: e for e in sampled}

        # Build inbox (stripped of ground_truth)
        inbox = [_strip_ground_truth(e) for e in sampled]

        self._task = task
        self._reward_calc = RewardCalculator()

        self._state = {
            "task_id": task_id,
            "step": 0,
            "done": False,
            "score": 0.0,
            "inbox": inbox,
            "processed": [],
            "action_history": [],
            "seed": seed,
            "last_action_result": None,
            "last_action_error": None,
        }

        return self._make_observation()

    def step(self, action: Action) -> Tuple[Observation, Any, bool, Dict[str, Any]]:
        """Apply action, compute reward, advance step counter."""
        if self._state is None:
            raise RuntimeError("No active episode. Call reset() first.")
        if self._state["done"]:
            raise RuntimeError("Episode is done. Call reset() first.")

        # Snapshot observation before action for reward calculation
        obs_before = self._make_observation()

        # Clear previous action result/error
        self._state["last_action_result"] = None
        self._state["last_action_error"] = None

        # Validate and apply action
        error = self._validate_action(action)
        if error:
            self._state["last_action_error"] = error
        else:
            self._apply_action(action)

        # Increment step
        self._state["step"] += 1

        # Record action in history
        self._state["action_history"].append(action.model_dump(exclude_none=True))

        # Snapshot observation after action
        obs_after = self._make_observation()

        # Compute reward
        reward = self._reward_calc.calculate(
            action=action,
            obs_before=obs_before,
            obs_after=obs_after,
            ground_truth=self._ground_truth,
        )

        # Check done condition
        done = (
            self._state["step"] >= MAX_STEPS
            or len(self._state["inbox"]) == 0
        )
        self._state["done"] = done

        # Compute score via grader
        gt_list = list(self._ground_truth.values())
        self._state["score"] = self._task.grade(self._state, gt_list)

        info: Dict[str, Any] = {
            "score": self._state["score"],
            "step": self._state["step"],
        }

        return obs_after, reward, done, info

    def state(self) -> EnvironmentState:
        """Return current episode metadata without mutating state."""
        if self._state is None:
            raise RuntimeError("No active episode. Call reset() first.")

        s = self._state
        return EnvironmentState(
            task_id=s["task_id"],
            step=s["step"],
            done=s["done"],
            score=s["score"],
            inbox_size=len(s["inbox"]),
            processed=len(s["processed"]),
            action_history=list(s["action_history"]),
            seed=s["seed"],
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_observation(self) -> Observation:
        """Build an Observation from current state (no ground_truth exposed)."""
        s = self._state
        task = self._task
        inbox_items = [EmailItem(**e) for e in s["inbox"]]
        return Observation(
            task_id=s["task_id"],
            goal=task.goal_description,
            inbox=inbox_items,
            processed_count=len(s["processed"]),
            total_count=len(s["inbox"]) + len(s["processed"]),
            step_number=s["step"],
            last_action_result=s["last_action_result"],
            last_action_error=s["last_action_error"],
            context={},
        )

    def _validate_action(self, action: Action) -> Optional[str]:
        """Return an error string if the action is invalid, else None."""
        at = action.action_type

        if at not in VALID_ACTION_TYPES:
            return f"Invalid action_type: {at!r}. Must be one of {sorted(VALID_ACTION_TYPES)}"

        if at == "classify":
            if not action.email_id:
                return "classify requires email_id"
            if not action.category:
                return "classify requires category"
            if action.category not in VALID_CATEGORIES:
                return f"Invalid category: {action.category!r}"
            if not self._email_in_inbox(action.email_id):
                return f"email_id {action.email_id!r} not found in inbox"

        elif at == "bulk_classify":
            if not action.category:
                return "bulk_classify requires category"
            if action.category not in VALID_CATEGORIES:
                return f"Invalid category: {action.category!r}"

        elif at == "reply":
            if not action.email_id:
                return "reply requires email_id"
            if not action.reply_body:
                return "reply requires reply_body"
            if not self._email_in_inbox(action.email_id):
                return f"email_id {action.email_id!r} not found in inbox"

        elif at == "request_info":
            if not action.email_id:
                return "request_info requires email_id"
            if not action.reply_body:
                return "request_info requires reply_body"
            if not self._email_in_inbox(action.email_id):
                return f"email_id {action.email_id!r} not found in inbox"

        elif at == "escalate":
            if not action.email_id:
                return "escalate requires email_id"
            if not action.escalate_to:
                return "escalate requires escalate_to"
            if not self._email_in_inbox(action.email_id):
                return f"email_id {action.email_id!r} not found in inbox"

        elif at == "archive":
            if not action.email_id:
                return "archive requires email_id"
            if not self._email_in_inbox(action.email_id):
                return f"email_id {action.email_id!r} not found in inbox"

        elif at == "snooze":
            if not action.email_id:
                return "snooze requires email_id"
            if action.snooze_hours is None:
                return "snooze requires snooze_hours"
            if not (1 <= action.snooze_hours <= 72):
                return f"snooze_hours must be between 1 and 72, got {action.snooze_hours}"
            if not self._email_in_inbox(action.email_id):
                return f"email_id {action.email_id!r} not found in inbox"

        elif at == "noop":
            pass  # No required fields

        return None

    def _email_in_inbox(self, email_id: str) -> bool:
        return any(e["id"] == email_id for e in self._state["inbox"])

    def _pop_from_inbox(self, email_id: str) -> Dict[str, Any]:
        """Remove and return the email dict from inbox."""
        inbox = self._state["inbox"]
        for i, e in enumerate(inbox):
            if e["id"] == email_id:
                return inbox.pop(i)
        raise KeyError(f"email_id {email_id!r} not in inbox")

    def _apply_action(self, action: Action) -> None:
        """Apply a validated action to the state."""
        at = action.action_type

        if at == "classify":
            email = self._pop_from_inbox(action.email_id)
            email = dict(email)
            email["assigned_category"] = action.category
            email.setdefault("reply_sent", False)
            email.setdefault("escalated", False)
            self._state["processed"].append(email)
            self._state["last_action_result"] = (
                f"Classified {action.email_id!r} as {action.category!r}"
            )

        elif at == "bulk_classify":
            inbox = self._state["inbox"]
            to_process = list(inbox)
            inbox.clear()
            for email in to_process:
                email = dict(email)
                email["assigned_category"] = action.category
                email.setdefault("reply_sent", False)
                email.setdefault("escalated", False)
                self._state["processed"].append(email)
            self._state["last_action_result"] = (
                f"Bulk classified {len(to_process)} emails as {action.category!r}"
            )

        elif at == "reply":
            email = self._pop_from_inbox(action.email_id)
            email = dict(email)
            email["reply_sent"] = True
            email.setdefault("escalated", False)
            self._state["processed"].append(email)
            self._state["last_action_result"] = f"Replied to {action.email_id!r}"

        elif at == "request_info":
            email = self._pop_from_inbox(action.email_id)
            email = dict(email)
            email["reply_sent"] = True
            email.setdefault("escalated", False)
            self._state["processed"].append(email)
            self._state["last_action_result"] = (
                f"Requested info from {action.email_id!r}"
            )

        elif at == "escalate":
            email = self._pop_from_inbox(action.email_id)
            email = dict(email)
            email["escalated"] = True
            email.setdefault("reply_sent", False)
            self._state["processed"].append(email)
            self._state["last_action_result"] = (
                f"Escalated {action.email_id!r} to {action.escalate_to!r}"
            )

        elif at == "archive":
            email = self._pop_from_inbox(action.email_id)
            email = dict(email)
            email.setdefault("reply_sent", False)
            email.setdefault("escalated", False)
            self._state["processed"].append(email)
            self._state["last_action_result"] = f"Archived {action.email_id!r}"

        elif at == "snooze":
            email = self._pop_from_inbox(action.email_id)
            email = dict(email)
            email.setdefault("reply_sent", False)
            email.setdefault("escalated", False)
            self._state["processed"].append(email)
            self._state["last_action_result"] = (
                f"Snoozed {action.email_id!r} for {action.snooze_hours}h"
            )

        elif at == "noop":
            self._state["last_action_result"] = "noop"
