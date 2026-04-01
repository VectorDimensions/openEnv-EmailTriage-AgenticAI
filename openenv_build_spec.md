# OpenEnv Hackathon — Complete Build Specification

> **Domain:** Email Triage & Response  
> **Target:** Kiro / Replit developers  
> **Goal:** Build, containerize, and deploy a fully compliant OpenEnv environment to Hugging Face Spaces

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Repository Structure](#2-repository-structure)
3. [openenv.yaml Manifest](#3-openenvyaml-manifest)
4. [Pydantic Models](#4-pydantic-models)
5. [Action Space](#5-action-space)
6. [Reward Function](#6-reward-function)
7. [Core Environment](#7-core-environment)
8. [Tasks & Graders](#8-tasks--graders)
9. [FastAPI Application](#9-fastapi-application)
10. [Synthetic Email Dataset](#10-synthetic-email-dataset)
11. [Dockerfile & Dependencies](#11-dockerfile--dependencies)
12. [inference.py Baseline Script](#12-inferencepy-baseline-script)
13. [Hugging Face Deployment](#13-hugging-face-deployment)
14. [Judging & Scoring](#14-judging--scoring)
15. [README Template](#15-readmemd-template)
16. [Quick-Start Checklist](#16-quick-start-checklist)

---

## 1. Project Overview

This is the complete build specification for an **OpenEnv-compliant reinforcement learning environment**.

**Domain: Email Triage & Response**

The agent reads an inbox, categorizes messages, drafts replies, and escalates critical items — mirroring what a human knowledge-worker does daily.

**Why Email Triage?**
- Universal and high-value — billions of emails processed by humans daily
- Clear success metrics with partial-progress signals
- Well-defined action space ideal for agent training and evaluation

**Hackathon Goal:**  
Submit a fully working OpenEnv environment to Hugging Face Spaces, pass `openenv validate`, run a reproducible `inference.py`, and score competitively across all 5 judging criteria.

---

## 2. Repository Structure

Create the following layout exactly. Every path referenced later in this document maps to this tree.

```
openenv-email-triage/
├── openenv.yaml              # Environment manifest (required by spec)
├── Dockerfile                # Container definition
├── requirements.txt          # Python dependencies
├── inference.py              # Baseline inference script (MUST be at root)
├── README.md                 # Documentation
├── app/
│   ├── __init__.py
│   ├── main.py               # FastAPI application entry point
│   ├── models.py             # Pydantic: Observation, Action, Reward, State
│   ├── environment.py        # Core env logic: reset(), step(), state()
│   ├── tasks.py              # Task definitions + grader functions
│   ├── reward.py             # Reward shaping logic
│   └── data/
│       ├── emails.json       # Synthetic email dataset (50+ emails)
│       └── templates.json    # Reply template library
└── tests/
    ├── test_models.py
    ├── test_environment.py
    └── test_graders.py
```

---

## 3. openenv.yaml Manifest

This file must exist at the repository root and pass `openenv validate`. Copy exactly:

```yaml
name: email-triage-env
version: "1.0.0"
description: >
  An OpenEnv environment simulating real-world email triage.
  The agent reads an inbox, categorises messages, drafts replies,
  and escalates urgent items across three difficulty levels.
tags:
  - openenv
  - email
  - triage
  - nlp
  - real-world
api_version: "1.0"
tasks:
  - id: task_easy
    name: Basic Email Classification
    difficulty: easy
  - id: task_medium
    name: Draft & Prioritise
    difficulty: medium
  - id: task_hard
    name: Full Inbox Zero
    difficulty: hard
endpoints:
  reset: POST /reset
  step:  POST /step
  state: GET  /state
```

---

## 4. Pydantic Models

**File:** `app/models.py`

All data crossing the API boundary must be typed with Pydantic. The OpenEnv validator checks field names and types — implement verbatim.

### 4.1 EmailItem & Observation

```python
from pydantic import BaseModel
from typing import List, Optional, Dict, Any

class EmailItem(BaseModel):
    id: str
    subject: str
    sender: str
    body: str
    timestamp: str          # ISO-8601
    priority_hint: str      # 'low' | 'normal' | 'high' | 'urgent'
    thread_id: Optional[str] = None

class Observation(BaseModel):
    task_id: str
    goal: str               # Human-readable task description
    inbox: List[EmailItem]  # Current visible emails
    processed_count: int    # Emails handled so far
    total_count: int        # Total emails in episode
    step_number: int
    last_action_result: Optional[str] = None
    last_action_error: Optional[str] = None
    context: Dict[str, Any] = {}
```

### 4.2 Action

```python
class Action(BaseModel):
    action_type: str        # See Section 5 for valid types
    email_id: Optional[str] = None
    category: Optional[str] = None   # 'spam'|'urgent'|'info'|'action_needed'|'newsletter'
    reply_body: Optional[str] = None
    escalate_to: Optional[str] = None
    archive: Optional[bool] = None
    snooze_hours: Optional[int] = None
```

### 4.3 Reward

```python
class Reward(BaseModel):
    value: float            # Step-level reward (-1.0 to +1.0)
    components: Dict[str, float]  # Breakdown for debugging
    cumulative: float       # Sum over the episode so far
```

### 4.4 State

```python
class EnvironmentState(BaseModel):
    task_id: str
    step: int
    done: bool
    score: float            # Running task score 0.0-1.0
    inbox_size: int
    processed: int
    action_history: List[Dict[str, Any]]
    seed: int
```

---

## 5. Action Space

The agent chooses exactly one action per step. All valid `action_type` values:

| `action_type` | Description & Required Fields |
|---|---|
| `classify` | Set the category of an email. Requires: `email_id`, `category` |
| `reply` | Send a reply to an email. Requires: `email_id`, `reply_body` |
| `escalate` | Flag email for human review. Requires: `email_id`, `escalate_to` |
| `archive` | Move email to archive. Requires: `email_id` |
| `snooze` | Defer email. Requires: `email_id`, `snooze_hours` (1–72) |
| `bulk_classify` | Classify all unclassified emails at once. Requires: `category` |
| `request_info` | Ask sender for clarification. Requires: `email_id`, `reply_body` |
| `noop` | Do nothing this step. No extra fields. Penalised after 3 consecutive noops. |

**Validation Rule:** If `email_id` is required but missing, or `category` is not one of the 5 valid values, set `last_action_error` in the next Observation and apply a `-0.1` reward penalty. Do **not** raise an HTTP error.

Valid categories: `spam` | `urgent` | `info` | `action_needed` | `newsletter`

---

## 6. Reward Function

**File:** `app/reward.py`

The reward function must provide **dense signal** across the full trajectory — not just at episode end.

### Reward Components

| Component | Value & Condition |
|---|---|
| `correct_classify` | +0.20 per email correctly classified against ground-truth label |
| `wrong_classify` | −0.15 per email classified with an incorrect label |
| `good_reply` | +0.30 if reply contains required keywords; +0.15 partial match |
| `bad_reply` | −0.20 if reply is empty, a single word, or over 500 words |
| `escalate_urgent` | +0.25 for escalating an email tagged `priority_hint=urgent` |
| `false_escalate` | −0.20 for escalating a non-urgent email |
| `inbox_zero_bonus` | +0.50 bonus when all emails processed in a single episode |
| `noop_penalty` | −0.10 per noop after the 3rd consecutive noop |
| `invalid_action` | −0.10 per malformed action (missing fields, bad category) |
| `efficiency_bonus` | +0.05 per step saved vs. baseline (max 10 steps saved) |

### Implementation Skeleton

```python
# app/reward.py
from app.models import Action, Observation, Reward
from typing import Dict

class RewardCalculator:
    def __init__(self):
        self.cumulative = 0.0
        self.consecutive_noops = 0

    def calculate(self, action: Action, obs_before: Observation,
                  obs_after: Observation, ground_truth: dict) -> Reward:
        components: Dict[str, float] = {}

        # --- Classification reward ---
        if action.action_type == 'classify' and action.email_id:
            gt = ground_truth.get(action.email_id, {}).get('category')
            if gt and gt == action.category:
                components['correct_classify'] = 0.20
            elif gt:
                components['wrong_classify'] = -0.15

        # --- Reply reward ---
        if action.action_type == 'reply' and action.email_id:
            body = action.reply_body or ''
            if len(body.split()) < 2 or len(body.split()) > 500:
                components['bad_reply'] = -0.20
            else:
                keywords = ground_truth.get(action.email_id, {}).get('reply_keywords', [])
                matched = sum(1 for kw in keywords if kw.lower() in body.lower())
                if keywords and matched == len(keywords):
                    components['good_reply'] = 0.30
                elif keywords and matched > 0:
                    components['good_reply'] = 0.15

        # --- Escalation reward ---
        if action.action_type == 'escalate' and action.email_id:
            hint = ground_truth.get(action.email_id, {}).get('priority_hint')
            if hint == 'urgent':
                components['escalate_urgent'] = 0.25
            else:
                components['false_escalate'] = -0.20

        # --- Noop penalty ---
        if action.action_type == 'noop':
            self.consecutive_noops += 1
            if self.consecutive_noops > 3:
                components['noop_penalty'] = -0.10
        else:
            self.consecutive_noops = 0

        # --- Invalid action ---
        if obs_after.last_action_error:
            components['invalid_action'] = -0.10

        total = sum(components.values())
        total = max(-1.0, min(1.0, total))   # Clip to [-1, 1]
        self.cumulative += total

        return Reward(value=total, components=components,
                      cumulative=self.cumulative)
```

---

## 7. Core Environment

**File:** `app/environment.py`

The environment class holds all mutable state. It must be:
- **Stateless between episodes** — `reset()` wipes everything
- **Deterministic** for a given seed

```python
import random, json, copy
from pathlib import Path
from app.models import Observation, Action, Reward, EnvironmentState
from app.reward import RewardCalculator
from app.tasks import TASK_REGISTRY

DATA_PATH = Path(__file__).parent / 'data'

class EmailTriageEnv:
    MAX_STEPS = 30

    def __init__(self):
        self._state: dict = {}
        self._rng = random.Random()
        self._reward_calc = RewardCalculator()
        self._ground_truth: dict = {}

    def reset(self, task_id: str = 'task_easy', seed: int = 42) -> Observation:
        self._rng.seed(seed)
        self._reward_calc = RewardCalculator()
        task = TASK_REGISTRY[task_id]
        emails = self._load_emails(task)
        self._ground_truth = {e['id']: e for e in emails}
        self._state = {
            'task_id': task_id,
            'step': 0,
            'done': False,
            'score': 0.0,
            'inbox': copy.deepcopy(emails),
            'processed': [],
            'action_history': [],
            'seed': seed,
        }
        return self._make_observation()

    def step(self, action: Action):
        if self._state.get('done'):
            raise RuntimeError('Episode is done. Call reset() first.')
        obs_before = self._make_observation()
        self._apply_action(action)
        self._state['step'] += 1
        obs_after = self._make_observation()
        reward = self._reward_calc.calculate(
            action, obs_before, obs_after, self._ground_truth)
        done = (self._state['step'] >= self.MAX_STEPS or
                len(self._state['inbox']) == 0)
        self._state['done'] = done
        self._state['score'] = self._compute_score()
        return obs_after, reward, done, {}

    def state(self) -> EnvironmentState:
        s = self._state
        return EnvironmentState(
            task_id=s['task_id'], step=s['step'], done=s['done'],
            score=s['score'], inbox_size=len(s['inbox']),
            processed=len(s['processed']),
            action_history=s['action_history'], seed=s['seed'])

    def _apply_action(self, action: Action):
        """
        Move email from inbox to processed list.
        Annotate with: assigned_category, reply_sent, escalated flags.
        Set last_action_error on Observation if action is invalid.
        Record action in action_history.
        """
        pass  # implement

    def _compute_score(self) -> float:
        task = TASK_REGISTRY[self._state['task_id']]
        return task.grade(self._state, self._ground_truth)

    def _make_observation(self) -> Observation:
        s = self._state
        task = TASK_REGISTRY[s.get('task_id', 'task_easy')]
        return Observation(
            task_id=s.get('task_id', 'task_easy'),
            goal=task.goal_description,
            inbox=s.get('inbox', []),
            processed_count=len(s.get('processed', [])),
            total_count=len(s.get('inbox', [])) + len(s.get('processed', [])),
            step_number=s.get('step', 0))

    def _load_emails(self, task) -> list:
        with open(DATA_PATH / 'emails.json') as f:
            all_emails = json.load(f)
        return self._rng.sample(all_emails, k=task.email_count)
```

---

## 8. Tasks & Graders

**File:** `app/tasks.py`

Three tasks with clear easy → medium → hard progression. Each grader returns a `float` in `[0.0, 1.0]`. Graders must be **deterministic** — same state + same ground_truth always produces the same score.

---

### Task 1 — Basic Email Classification `[EASY]`

**Emails:** 10  
**Description:** The agent receives 10 emails. Its only job is to assign the correct category to each one.  
**Objective:** Classify all 10 emails with the correct category from the ground-truth label.  
**Grader:** `score = correctly_classified / total_emails` — partial credit for each correct email.  
**Reward signal:** Dense — +0.20 per correct classification, −0.15 per wrong. No reply needed.

---

### Task 2 — Draft & Prioritise `[MEDIUM]`

**Emails:** 15  
**Description:** The agent must classify each email, draft replies for `action_needed` emails, and escalate all `urgent` items.  
**Objective:** Classify 15 emails correctly AND draft replies for action_needed AND escalate all urgent.  
**Grader:**
```
score = 0.40 * (correct_classifications / 15)
      + 0.35 * (good_replies / action_needed_count)
      + 0.25 * (escalated_urgent / urgent_count)
```
**Reward signal:** Multi-component — classification, reply quality (keyword check), escalation all independently rewarded.

---

### Task 3 — Full Inbox Zero `[HARD]`

**Emails:** 25  
**Description:** The agent must achieve inbox zero — every email classified, replies sent, urgent items escalated, low-value mail archived — within 30 steps.  
**Objective:** Process all 25 emails optimally within the step budget.  
**Grader:**
```
score = 0.30 * classification_accuracy
      + 0.25 * reply_quality
      + 0.20 * escalation_accuracy
      + 0.15 * efficiency_score
      + 0.10 * inbox_zero_bonus
```
**Reward signal:** Efficiency sub-score penalises wasted steps. Inbox zero bonus only awarded if all emails handled.

---

### Grader Implementation

```python
# app/tasks.py
from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class Task:
    id: str
    name: str
    difficulty: str
    email_count: int
    goal_description: str

    def grade(self, state: Dict[str, Any], ground_truth: Dict) -> float:
        raise NotImplementedError


class EasyTask(Task):
    def grade(self, state, ground_truth) -> float:
        processed = state.get('processed', [])
        if not processed:
            return 0.0
        correct = sum(
            1 for p in processed
            if ground_truth.get(p['id'], {}).get('category') == p.get('assigned_category')
        )
        return round(correct / self.email_count, 4)


class MediumTask(Task):
    def grade(self, state, ground_truth) -> float:
        processed = state.get('processed', [])
        total = self.email_count

        # Component 1: classification
        correct_cls = sum(
            1 for p in processed
            if ground_truth.get(p['id'], {}).get('category') == p.get('assigned_category')
        )
        cls_score = correct_cls / total

        # Component 2: replies on action_needed
        action_needed = [p for p in processed if
                         ground_truth.get(p['id'], {}).get('category') == 'action_needed']
        replied = [p for p in action_needed if p.get('reply_sent')]
        reply_score = (len(replied) / len(action_needed)) if action_needed else 1.0

        # Component 3: escalation of urgent
        urgent = [p for p in processed if
                  ground_truth.get(p['id'], {}).get('priority_hint') == 'urgent']
        escalated = [p for p in urgent if p.get('escalated')]
        esc_score = (len(escalated) / len(urgent)) if urgent else 1.0

        return round(0.4 * cls_score + 0.35 * reply_score + 0.25 * esc_score, 4)


class HardTask(Task):
    def grade(self, state, ground_truth) -> float:
        processed = state.get('processed', [])
        total = self.email_count
        step = state.get('step', 30)

        correct_cls = sum(
            1 for p in processed
            if ground_truth.get(p['id'], {}).get('category') == p.get('assigned_category')
        )
        cls_score = correct_cls / total

        action_needed = [p for p in processed if
                         ground_truth.get(p['id'], {}).get('category') == 'action_needed']
        replied = [p for p in action_needed if p.get('reply_sent')]
        reply_score = (len(replied) / len(action_needed)) if action_needed else 1.0

        urgent = [p for p in processed if
                  ground_truth.get(p['id'], {}).get('priority_hint') == 'urgent']
        escalated = [p for p in urgent if p.get('escalated')]
        esc_score = (len(escalated) / len(urgent)) if urgent else 1.0

        # Efficiency: fewer steps = better (baseline = 30)
        efficiency = max(0.0, (30 - step) / 30)

        # Inbox zero bonus
        inbox_zero = 1.0 if len(state.get('inbox', [])) == 0 else 0.0

        return round(
            0.30 * cls_score +
            0.25 * reply_score +
            0.20 * esc_score +
            0.15 * efficiency +
            0.10 * inbox_zero,
            4
        )


# Registry
TASK_REGISTRY: Dict[str, Task] = {
    'task_easy': EasyTask(
        id='task_easy', name='Basic Email Classification',
        difficulty='easy', email_count=10,
        goal_description='Classify all 10 emails correctly.'),
    'task_medium': MediumTask(
        id='task_medium', name='Draft & Prioritise',
        difficulty='medium', email_count=15,
        goal_description='Classify, reply to action_needed, and escalate urgent emails.'),
    'task_hard': HardTask(
        id='task_hard', name='Full Inbox Zero',
        difficulty='hard', email_count=25,
        goal_description='Achieve inbox zero: classify, reply, escalate, archive within 30 steps.'),
}
```

---

## 9. FastAPI Application

**File:** `app/main.py`

The HTTP layer is thin. All business logic stays in `environment.py` and `tasks.py`. The app runs on **port 7860** (required by Hugging Face Spaces).

```python
from fastapi import FastAPI
from pydantic import BaseModel
from app.models import Action, Observation, Reward, EnvironmentState
from app.environment import EmailTriageEnv

app = FastAPI(title='OpenEnv: Email Triage', version='1.0.0')
env = EmailTriageEnv()

class ResetRequest(BaseModel):
    task_id: str = 'task_easy'
    seed: int = 42

class StepResponse(BaseModel):
    observation: Observation
    reward: Reward
    done: bool
    info: dict = {}

@app.post('/reset', response_model=Observation)
def reset(req: ResetRequest):
    return env.reset(task_id=req.task_id, seed=req.seed)

@app.post('/step', response_model=StepResponse)
def step(action: Action):
    obs, reward, done, info = env.step(action)
    return StepResponse(observation=obs, reward=reward, done=done, info=info)

@app.get('/state', response_model=EnvironmentState)
def state():
    return env.state()

@app.get('/health')
def health():
    return {'status': 'ok', 'environment': 'email-triage-env'}

if __name__ == '__main__':
    import uvicorn
    uvicorn.run('app.main:app', host='0.0.0.0', port=7860, reload=False)
```

---

## 10. Synthetic Email Dataset

**File:** `app/data/emails.json`

Generate at least **50 emails** with ground-truth labels. Minimum distribution:

| Category | Count |
|---|---|
| `urgent` | 8 |
| `action_needed` | 12 |
| `info` | 15 |
| `newsletter` | 10 |
| `spam` | 5 |
| **Total** | **50** |

> **Important:** The hard task samples 25 emails. Ensure at least 2 `urgent` emails always appear so the escalation grader functions correctly.

### Schema (each email)

```json
{
  "id": "e001",
  "subject": "URGENT: Server down in prod",
  "sender": "alerts@infra.company.com",
  "body": "Production server us-east-1 is unreachable since 14:32 UTC. Impact: all API calls failing.",
  "timestamp": "2024-03-15T14:35:00Z",
  "priority_hint": "urgent",
  "thread_id": null,
  "ground_truth": {
    "category": "urgent",
    "requires_reply": true,
    "requires_escalation": true,
    "reply_keywords": ["acknowledged", "investigating", "ETA"]
  }
}
```

---

## 11. Dockerfile & Dependencies

### Dockerfile

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (layer-cached)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Hugging Face Spaces requires port 7860
EXPOSE 7860

# Health-check so HF knows the Space is live
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
  CMD curl -f http://localhost:7860/health || exit 1

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
```

### requirements.txt

```
fastapi==0.111.0
uvicorn[standard]==0.29.0
pydantic==2.7.0
openai==1.30.0
httpx==0.27.0
python-dotenv==1.0.1
pytest==8.2.0
pytest-asyncio==0.23.6
```

### Build & Run Locally

```bash
docker build -t email-triage .
docker run -p 7860:7860 email-triage

# Verify
curl http://localhost:7860/health
curl -X POST http://localhost:7860/reset -H "Content-Type: application/json" \
     -d '{"task_id": "task_easy", "seed": 42}'
```

---

## 12. inference.py Baseline Script

This file **must be named `inference.py`** and placed at the **repository root**.

- Reads all credentials from environment variables
- Uses the OpenAI client **only** (no direct HTTP to LLM)
- Target runtime: **under 10 minutes** for all 3 tasks

```python
"""
inference.py — Baseline inference script for OpenEnv Email Triage.

Required env vars:
  API_BASE_URL   Base URL for the OpenAI-compatible LLM API
  MODEL_NAME     Model identifier (e.g. gpt-4o-mini)
  HF_TOKEN       Hugging Face / API key (used as OpenAI API key)
  ENV_BASE_URL   URL of the running OpenEnv environment (default: http://localhost:7860)
"""
import os, json
import httpx
from openai import OpenAI

API_BASE_URL = os.environ['API_BASE_URL']
MODEL_NAME   = os.environ['MODEL_NAME']
HF_TOKEN     = os.environ['HF_TOKEN']
ENV_URL      = os.getenv('ENV_BASE_URL', 'http://localhost:7860')
MAX_STEPS    = 30
TEMPERATURE  = 0.0

client = OpenAI(api_key=HF_TOKEN, base_url=API_BASE_URL)

SYSTEM_PROMPT = """
You are an email triage agent. At each step you receive an inbox and must
output a single JSON action. Valid action_types:
  classify, reply, escalate, archive, snooze, bulk_classify, request_info, noop

Always output ONLY a JSON object, no markdown, no prose.
Example: {"action_type": "classify", "email_id": "e001", "category": "urgent"}
"""

def env_reset(task_id: str, seed: int = 42) -> dict:
    r = httpx.post(f'{ENV_URL}/reset', json={'task_id': task_id, 'seed': seed})
    r.raise_for_status()
    return r.json()

def env_step(action: dict) -> dict:
    r = httpx.post(f'{ENV_URL}/step', json=action)
    r.raise_for_status()
    return r.json()

def parse_action(text: str) -> dict:
    try:
        return json.loads(text.strip())
    except Exception:
        return {'action_type': 'noop'}

def run_task(task_id: str) -> float:
    print(f'\n=== Task: {task_id} ===')
    obs = env_reset(task_id=task_id, seed=42)
    print(f'Goal: {obs["goal"]}')
    cumulative_reward = 0.0

    for step in range(1, MAX_STEPS + 1):
        messages = [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': (
                f'Step: {step}/{MAX_STEPS}\n'
                f'Inbox ({len(obs["inbox"])} emails):\n'
                f'{json.dumps(obs["inbox"], indent=2)}'
            )},
        ]
        try:
            completion = client.chat.completions.create(
                model=MODEL_NAME, messages=messages,
                temperature=TEMPERATURE, max_tokens=256)
            action_text = completion.choices[0].message.content or '{}'
        except Exception as e:
            print(f'  Model error: {e} — using noop')
            action_text = '{}'

        action = parse_action(action_text)
        print(f'  Step {step}: {action}')

        result = env_step(action)
        obs = result['observation']
        reward = result['reward']['value']
        cumulative_reward += reward
        print(f'    reward={reward:+.3f}  cumulative={cumulative_reward:+.3f}  done={result["done"]}')

        if result['done']:
            break

    print(f'  Final score: {cumulative_reward:.3f}')
    return cumulative_reward

def main():
    results = {}
    for task_id in ['task_easy', 'task_medium', 'task_hard']:
        results[task_id] = run_task(task_id)

    print('\n=== BASELINE RESULTS ===')
    for task, score in results.items():
        print(f'  {task}: {score:.3f}')

if __name__ == '__main__':
    main()
```

---

## 13. Hugging Face Deployment

The HF Space must be a **Docker Space** (not Gradio or Streamlit).

### Steps

1. Create a new Space at [huggingface.co/new-space](https://huggingface.co/new-space) — select **Docker** as the Space SDK
2. Push the repository — the Space will auto-build from your Dockerfile
3. Add the **`openenv`** tag in Space Settings → Tags
4. Set Space secrets: `API_BASE_URL`, `MODEL_NAME`, `HF_TOKEN`
5. Verify the Space returns HTTP 200 on `GET /health` and accepts `POST /reset`

> **Critical:** The `openenv` tag is how the automated judging pipeline discovers your environment. Without it, the submission will not be evaluated.

---

## 14. Judging & Scoring

| Criterion | Weight | Key Signals |
|---|---|---|
| Real-world Utility | 30% | Genuine task domain; useful for RL/agent evaluation; fills a real gap |
| Task & Grader Quality | 25% | 3+ tasks with 0.0–1.0 scores; deterministic graders; hard task challenges frontier models |
| Environment Design | 20% | Clean `reset()`; well-typed action/obs spaces; dense reward; sensible episode boundaries |
| Code Quality & Spec | 15% | `openenv validate` passes; `docker build` works; HF Space deploys; baseline reproduces |
| Creativity & Novelty | 10% | Novel domain; interesting reward mechanics; engaging environment design |

### Pre-submission Checklist (all must pass or disqualified)

- [ ] HF Space returns 200 on `/health` and `/reset`
- [ ] `openenv validate` passes on `openenv.yaml`
- [ ] `docker build && docker run` works locally
- [ ] `inference.py` runs to completion without error
- [ ] All 3 task graders return values in `[0.0, 1.0]`

---

## 15. README.md Template

Copy this and fill in your baseline scores after running `inference.py`.

```markdown
# OpenEnv: Email Triage Environment

## Description
An OpenEnv RL environment where an AI agent processes a realistic email inbox.
The agent must classify messages, draft appropriate replies, escalate urgent
items, and achieve inbox zero across three difficulty levels.

## Action Space
Discrete: `classify` | `reply` | `escalate` | `archive` | `snooze` |
          `bulk_classify` | `request_info` | `noop`

See `app/models.py` for the full Action schema.

## Observation Space
Structured JSON: task metadata + inbox (list of EmailItem) + step counters.
See `app/models.py` → `Observation`.

## Tasks

| Task ID      | Difficulty | Emails | Key Challenge               |
|--------------|------------|--------|-----------------------------|
| task_easy    | Easy       | 10     | Classification only         |
| task_medium  | Medium     | 15     | Classify + reply + escalate |
| task_hard    | Hard       | 25     | Inbox zero in 30 steps      |

## Setup

```bash
docker build -t email-triage .
docker run -p 7860:7860 \
  -e API_BASE_URL=<your_api_base> \
  -e MODEL_NAME=<model_name> \
  -e HF_TOKEN=<your_token> \
  email-triage
```

## Baseline Scores

| Task         | Score  |
|--------------|--------|
| task_easy    | X.XXX  |
| task_medium  | X.XXX  |
| task_hard    | X.XXX  |

Run `python inference.py` to reproduce.
```

---

## 16. Quick-Start Checklist

Use this to track implementation progress from zero to submission:

- [ ] Create repository with structure from Section 2
- [ ] Write `openenv.yaml` (Section 3) — validate with `openenv validate`
- [ ] Implement Pydantic models in `app/models.py` (Section 4)
- [ ] Define action space validation in `app/environment.py` (Section 5)
- [ ] Implement reward components in `app/reward.py` (Section 6)
- [ ] Implement `reset()`, `step()`, `state()` in `app/environment.py` (Section 7)
- [ ] Define all 3 task graders in `app/tasks.py` (Section 8)
- [ ] Wire up FastAPI endpoints in `app/main.py` (Section 9)
- [ ] Generate 50+ synthetic emails in `app/data/emails.json` (Section 10)
- [ ] Write `Dockerfile` and `requirements.txt` (Section 11)
- [ ] Write `inference.py` at repo root (Section 12)
- [ ] Build and run Docker container locally — verify `/health` returns 200
- [ ] Deploy to Hugging Face Spaces Docker Space — add `openenv` tag
- [ ] Run `inference.py` against live Space — record baseline scores in README
- [ ] Run `openenv validate` — confirm all checks pass before submitting

---

*Build Specification v1.0 — OpenEnv Email Triage Hackathon Submission*
