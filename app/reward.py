from __future__ import annotations

from typing import Any, Dict, Optional

from app.models import Action, Observation, Reward


class RewardCalculator:
    """Computes per-step reward components and tracks cumulative reward."""

    def __init__(self) -> None:
        self.cumulative: float = 0.0
        self.consecutive_noops: int = 0

    def calculate(
        self,
        action: Action,
        obs_before: Observation,
        obs_after: Observation,
        ground_truth: Dict[str, Any],
    ) -> Reward:
        components: Dict[str, float] = {}
        step_value: float = 0.0

        action_type = action.action_type

        # --- invalid_action penalty ---
        if obs_after.last_action_error is not None:
            components["invalid_action"] = -0.10
            step_value += -0.10

        # --- noop tracking ---
        if action_type == "noop":
            self.consecutive_noops += 1
            if self.consecutive_noops > 3:
                components["noop_penalty"] = -0.10
                step_value += -0.10
        else:
            self.consecutive_noops = 0

        # --- classify / bulk_classify reward ---
        if action_type in ("classify", "bulk_classify") and obs_after.last_action_error is None:
            email_id = action.email_id
            category = action.category

            if action_type == "classify" and email_id and category:
                gt_entry = ground_truth.get(email_id)
                if gt_entry is not None:
                    gt_category = gt_entry.get("ground_truth", {}).get("category")
                    if gt_category is None:
                        gt_category = gt_entry.get("category")
                    if category == gt_category:
                        components["correct_classify"] = 0.20
                        step_value += 0.20
                    else:
                        components["wrong_classify"] = -0.15
                        step_value += -0.15

            elif action_type == "bulk_classify" and category:
                # Award per-email classification rewards for all emails that were
                # unclassified before this action (i.e. still in inbox before step).
                correct = 0
                wrong = 0
                before_ids = {e.id for e in obs_before.inbox}
                for eid in before_ids:
                    gt_entry = ground_truth.get(eid)
                    if gt_entry is None:
                        continue
                    gt_category = gt_entry.get("ground_truth", {}).get("category")
                    if gt_category is None:
                        gt_category = gt_entry.get("category")
                    if category == gt_category:
                        correct += 1
                    else:
                        wrong += 1
                if correct > 0:
                    components["correct_classify"] = round(0.20 * correct, 10)
                    step_value += 0.20 * correct
                if wrong > 0:
                    components["wrong_classify"] = round(-0.15 * wrong, 10)
                    step_value += -0.15 * wrong

        # --- reply / request_info reward ---
        if action_type in ("reply", "request_info") and obs_after.last_action_error is None:
            email_id = action.email_id
            reply_body = action.reply_body or ""
            words = reply_body.split()
            word_count = len(words)

            if word_count < 2 or word_count > 500:
                components["bad_reply"] = -0.20
                step_value += -0.20
            else:
                if email_id:
                    gt_entry = ground_truth.get(email_id)
                    if gt_entry is not None:
                        keywords: list = (
                            gt_entry.get("ground_truth", {}).get("reply_keywords")
                            or gt_entry.get("reply_keywords")
                            or []
                        )
                        if keywords:
                            body_lower = reply_body.lower()
                            matched = [kw for kw in keywords if kw.lower() in body_lower]
                            if len(matched) == len(keywords):
                                components["good_reply"] = 0.30
                                step_value += 0.30
                            elif len(matched) >= 1:
                                components["good_reply"] = 0.15
                                step_value += 0.15

        # --- escalate reward ---
        if action_type == "escalate" and obs_after.last_action_error is None:
            email_id = action.email_id
            if email_id:
                gt_entry = ground_truth.get(email_id)
                if gt_entry is not None:
                    priority = (
                        gt_entry.get("ground_truth", {}).get("priority_hint")
                        or gt_entry.get("priority_hint")
                    )
                    if priority == "urgent":
                        components["escalate_urgent"] = 0.25
                        step_value += 0.25
                    else:
                        components["false_escalate"] = -0.20
                        step_value += -0.20

        # --- inbox zero bonus ---
        if (
            obs_after.processed_count == obs_after.total_count
            and obs_after.total_count > 0
        ):
            components["inbox_zero_bonus"] = 0.50
            step_value += 0.50

        # --- clip step value ---
        clipped = max(-1.0, min(1.0, step_value))

        # --- update cumulative ---
        self.cumulative += clipped

        return Reward(
            value=clipped,
            components=components,
            cumulative=self.cumulative,
        )
