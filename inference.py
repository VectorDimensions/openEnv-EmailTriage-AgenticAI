"""
inference.py — Baseline inference script for OpenEnv Email Triage.

Required env vars:
  API_BASE_URL   Base URL for the OpenAI-compatible LLM API
  MODEL_NAME     Model identifier (e.g. gpt-4o-mini)
  HF_TOKEN       Hugging Face / API key (used as OpenAI API key)
  ENV_BASE_URL   URL of the running OpenEnv environment (default: http://localhost:7860)
"""
import os
import json
import httpx
from openai import OpenAI

API_BASE_URL = os.environ["API_BASE_URL"]
MODEL_NAME   = os.environ["MODEL_NAME"]
HF_TOKEN     = os.environ["HF_TOKEN"]
ENV_URL      = os.getenv("ENV_BASE_URL", "http://localhost:7860")
MAX_STEPS    = 30
TEMPERATURE  = 0.0

client = OpenAI(api_key=HF_TOKEN, base_url=API_BASE_URL)

SYSTEM_PROMPT = """
You are an email triage agent. At each step you receive an inbox and must
output a single JSON action. Valid action_types:
  classify, reply, escalate, archive, snooze, bulk_classify, request_info, noop

Valid categories: spam, urgent, info, action_needed, newsletter

Always output ONLY a JSON object, no markdown, no prose.
Example: {"action_type": "classify", "email_id": "e001", "category": "urgent"}
"""


def env_reset(task_id: str, seed: int = 42) -> dict:
    r = httpx.post(f"{ENV_URL}/reset", json={"task_id": task_id, "seed": seed}, timeout=30)
    r.raise_for_status()
    return r.json()


def env_step(action: dict) -> dict:
    r = httpx.post(f"{ENV_URL}/step", json=action, timeout=30)
    r.raise_for_status()
    return r.json()


def parse_action(text: str) -> dict:
    try:
        return json.loads(text.strip())
    except Exception:
        return {"action_type": "noop"}


def run_task(task_id: str) -> float:
    print(f"\n=== Task: {task_id} ===")
    obs = env_reset(task_id=task_id, seed=42)
    print(f"Goal: {obs['goal']}")
    cumulative_reward = 0.0

    for step in range(1, MAX_STEPS + 1):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"Step: {step}/{MAX_STEPS}\n"
                f"Inbox ({len(obs['inbox'])} emails):\n"
                f"{json.dumps(obs['inbox'], indent=2)}"
            )},
        ]
        try:
            completion = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=TEMPERATURE,
                max_tokens=256,
            )
            action_text = completion.choices[0].message.content or "{}"
        except Exception as e:
            print(f"  Model error: {e} — using noop")
            action_text = "{}"

        action = parse_action(action_text)
        print(f"  Step {step}: {action}")

        result = env_step(action)
        obs = result["observation"]
        reward = result["reward"]["value"]
        cumulative_reward += reward
        print(f"    reward={reward:+.3f}  cumulative={cumulative_reward:+.3f}  done={result['done']}")

        if result["done"]:
            break

    print(f"  Final score: {cumulative_reward:.3f}")
    return cumulative_reward


def main():
    results = {}
    for task_id in ["task_easy", "task_medium", "task_hard"]:
        results[task_id] = run_task(task_id)

    print("\n=== BASELINE RESULTS ===")
    for task, score in results.items():
        print(f"  {task}: {score:.3f}")


if __name__ == "__main__":
    main()
