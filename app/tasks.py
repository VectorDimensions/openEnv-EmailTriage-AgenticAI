from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class Task:
    id: str
    name: str
    difficulty: str
    email_count: int
    goal_description: str

    def grade(self, state: Dict[str, Any], ground_truth: List[Dict[str, Any]]) -> float:
        raise NotImplementedError


@dataclass
class EasyTask(Task):
    """10 emails, classify only. Score = correct / 10."""

    def grade(self, state: Dict[str, Any], ground_truth: List[Dict[str, Any]]) -> float:
        processed: List[Dict[str, Any]] = state.get("processed", [])
        if not processed:
            return 0.0

        gt_map = {gt["id"]: gt for gt in ground_truth}
        correct = sum(
            1
            for p in processed
            if gt_map.get(p["id"], {}).get("ground_truth", {}).get("category") == p.get("assigned_category")
        )
        return round(correct / 10, 4)


@dataclass
class MediumTask(Task):
    """15 emails. Score = 0.40*cls + 0.35*reply + 0.25*esc."""

    def grade(self, state: Dict[str, Any], ground_truth: List[Dict[str, Any]]) -> float:
        processed: List[Dict[str, Any]] = state.get("processed", [])
        if not processed:
            return 0.0

        gt_map = {gt["id"]: gt for gt in ground_truth}

        correct = sum(
            1
            for p in processed
            if gt_map.get(p["id"], {}).get("ground_truth", {}).get("category") == p.get("assigned_category")
        )
        cls_score = correct / 15

        action_needed = [gt for gt in ground_truth if gt.get("ground_truth", {}).get("requires_reply")]
        if action_needed:
            good_replies = sum(
                1
                for p in processed
                if p.get("reply_sent")
                and gt_map.get(p["id"], {}).get("ground_truth", {}).get("requires_reply")
            )
            reply_score = good_replies / len(action_needed)
        else:
            reply_score = 1.0

        urgent = [gt for gt in ground_truth if gt.get("ground_truth", {}).get("category") == "urgent"]
        if urgent:
            escalated = sum(
                1
                for p in processed
                if p.get("escalated")
                and gt_map.get(p["id"], {}).get("ground_truth", {}).get("category") == "urgent"
            )
            esc_score = escalated / len(urgent)
        else:
            esc_score = 1.0

        return round(0.40 * cls_score + 0.35 * reply_score + 0.25 * esc_score, 4)


@dataclass
class HardTask(Task):
    """25 emails. Score = 0.30*cls + 0.25*reply + 0.20*esc + 0.15*efficiency + 0.10*inbox_zero."""

    def grade(self, state: Dict[str, Any], ground_truth: List[Dict[str, Any]]) -> float:
        processed: List[Dict[str, Any]] = state.get("processed", [])
        if not processed:
            return 0.0

        gt_map = {gt["id"]: gt for gt in ground_truth}

        correct = sum(
            1
            for p in processed
            if gt_map.get(p["id"], {}).get("ground_truth", {}).get("category") == p.get("assigned_category")
        )
        cls_score = correct / 25

        action_needed = [gt for gt in ground_truth if gt.get("ground_truth", {}).get("requires_reply")]
        if action_needed:
            good_replies = sum(
                1
                for p in processed
                if p.get("reply_sent")
                and gt_map.get(p["id"], {}).get("ground_truth", {}).get("requires_reply")
            )
            reply_score = good_replies / len(action_needed)
        else:
            reply_score = 1.0

        urgent = [gt for gt in ground_truth if gt.get("ground_truth", {}).get("category") == "urgent"]
        if urgent:
            escalated = sum(
                1
                for p in processed
                if p.get("escalated")
                and gt_map.get(p["id"], {}).get("ground_truth", {}).get("category") == "urgent"
            )
            esc_score = escalated / len(urgent)
        else:
            esc_score = 1.0

        step = state.get("step", 0)
        efficiency = max(0.0, (30 - step) / 30)

        inbox_zero = 1.0 if not state.get("inbox") else 0.0

        return round(
            0.30 * cls_score
            + 0.25 * reply_score
            + 0.20 * esc_score
            + 0.15 * efficiency
            + 0.10 * inbox_zero,
            4,
        )


TASK_REGISTRY: Dict[str, Task] = {
    "task_easy": EasyTask(
        id="task_easy",
        name="Easy Email Triage",
        difficulty="easy",
        email_count=10,
        goal_description="Classify all 10 emails correctly.",
    ),
    "task_medium": MediumTask(
        id="task_medium",
        name="Medium Email Triage",
        difficulty="medium",
        email_count=15,
        goal_description="Classify, reply to action_needed, and escalate urgent emails.",
    ),
    "task_hard": HardTask(
        id="task_hard",
        name="Hard Email Triage",
        difficulty="hard",
        email_count=25,
        goal_description="Achieve inbox zero: classify, reply, escalate, archive within 30 steps.",
    ),
}
