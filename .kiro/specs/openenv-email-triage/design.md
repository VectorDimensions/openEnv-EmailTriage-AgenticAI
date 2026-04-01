# Design Document: OpenEnv Email Triage Environment

## Overview

The OpenEnv Email Triage Environment is a reinforcement learning environment that simulates a realistic email inbox management task. An AI agent interacts with the environment via a standard HTTP API, processing emails through classification, reply drafting, escalation, and archival actions across three difficulty levels.

The system is deployed as a FastAPI application inside a Docker container on Hugging Face Spaces, exposing the OpenEnv protocol (`/reset`, `/step`, `/state`) on port 7860. A valid `openenv.yaml` manifest at the repository root enables automated discovery and validation by the judging pipeline.

### Key Design Goals

- Full compliance with the OpenEnv protocol (manifest, endpoints, data shapes)
- Dense, multi-component reward signal to guide agent learning at every step
- Deterministic episode replay given the same `task_id` and `seed`
- Clean separation between HTTP layer, environment logic, reward calculation, and task grading
- Lossless JSON serialisation/deserialisation for all API payloads

---

## Architecture

The system follows a layered architecture with a thin HTTP facade over a stateful environment core.

```mermaid
graph TD
    Agent["External Agent / inference.py"]
    API["FastAPI Layer\napp/main.py\nport 7860"]
    Env["EmailTriageEnv\napp/environment.py"]
    Reward["RewardCalculator\napp/reward.py"]
    Tasks["TASK_REGISTRY\napp/tasks.py"]
    Models["Pydantic Models\napp/models.py"]
    Data["emails.json\napp/data/"]

    Agent -->|HTTP POST /reset, /step\nGET /state, /health| API
    API --> Env
    Env --> Reward
    Env --> Tasks
    Env --> Data
    API --> Models
    Env --> Models
```

### Request Flow

```mermaid
sequenceDiagram
    participant A as Agent
    participant F as FastAPI
    participant E as EmailTriageEnv
    participant R as RewardCalculator
    participant T as Task/Grader

    A->>F: POST /reset {task_id, seed}
    F->>E: reset(task_id, seed)
    E->>T: lookup task config
    E->>E: seed RNG, sample emails
    E-->>F: Observation
    F-->>A: Observation JSON

    loop Each Step
        A->>F: POST /step {action}
        F->>E: step(action)
        E->>E: apply_action()
        E->>R: calculate(action, obs_before, obs_after, ground_truth)
        R-->>E: Reward
        E->>T: grade(state, ground_truth)
        E-->>F: (obs, reward, done, info)
        F-->>A: StepResponse JSON
    end
```

### Component Responsibilities

| Component | File | Responsibility |
|---|---|---|
| FastAPI app | `app/main.py` | HTTP routing, request/response serialisation |
| Environment | `app/environment.py` | Episode state, action application, determinism |
| Reward | `app/reward.py` | Per-step reward computation, cumulative tracking |
| Tasks | `app/tasks.py` | Task configs, grader implementations |
| Models | `app/models.py` | Pydantic schemas for all API payloads |
| Dataset | `app/data/emails.json` | 50+ synthetic emails with ground-truth labels |
| Manifest | `openenv.yaml` | OpenEnv discovery and validation |
| Inference | `inference.py` | Baseline LLM agent script |

---

## Components and Interfaces

### HTTP Endpoints

| Method | Path | Request Body | Response |
|---|---|---|---|
| `POST` | `/reset` | `{task_id: str, seed: int}` | `Observation` |
| `POST` | `/step` | `Action` | `StepResponse` |
| `GET` | `/state` | — | `EnvironmentState` |
| `GET` | `/health` | — | `{status, environment}` |

### Action Space

Eight valid `action_type` values across five categories:

| Category | Action Types | Required Fields |
|---|---|---|
| Classification | `classify` | `email_id`, `category` |
| Classification | `bulk_classify` | `category` |
| Communication | `reply` | `email_id`, `reply_body` |
| Communication | `request_info` | `email_id`, `reply_body` |
| Escalation | `escalate` | `email_id`, `escalate_to` |
| Management | `archive` | `email_id` |
| Management | `snooze` | `email_id`, `snooze_hours` (1–72) |
| Control | `noop` | — |

Valid `category` values: `spam`, `urgent`, `info`, `action_needed`, `newsletter`

### Reward Components

| Component Key | Value | Trigger |
|---|---|---|
| `correct_classify` | +0.20 | Category matches ground truth |
| `wrong_classify` | −0.15 | Category does not match ground truth |
| `good_reply` | +0.30 / +0.15 | All / partial keyword match |
| `bad_reply` | −0.20 | Reply < 2 words or > 500 words |
| `escalate_urgent` | +0.25 | Escalating a ground-truth urgent email |
| `false_escalate` | −0.20 | Escalating a non-urgent email |
| `inbox_zero_bonus` | +0.50 | All emails processed in episode |
| `noop_penalty` | −0.10 | Consecutive noops > 3 |
| `invalid_action` | −0.10 | Missing required field or invalid category |

Step reward is clipped to `[−1.0, +1.0]` before returning.

### Task Registry

| Task ID | Difficulty | Email Count | Grader Formula |
|---|---|---|---|
| `task_easy` | easy | 10 | `correct / 10` |
| `task_medium` | medium | 15 | `0.40*cls + 0.35*reply + 0.25*esc` |
| `task_hard` | hard | 25 | `0.30*cls + 0.25*reply + 0.20*esc + 0.15*efficiency + 0.10*inbox_zero` |

All graders return `float` in `[0.0, 1.0]`, rounded to 4 decimal places. Zero-denominator sub-components default to `1.0` (fully satisfied).

---

## Data Models

All API payloads are typed with Pydantic v2. Ground-truth data is stored server-side and never exposed in any API response.

### EmailItem

```python
class EmailItem(BaseModel):
    id: str
    subject: str
    sender: str
    body: str
    timestamp: str          # ISO-8601, e.g. "2024-03-15T14:35:00Z"
    priority_hint: str      # 'low' | 'normal' | 'high' | 'urgent'
    thread_id: Optional[str] = None
```

### Observation

```python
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
```

### Action

```python
class Action(BaseModel):
    action_type: str
    email_id: Optional[str] = None
    category: Optional[str] = None
    reply_body: Optional[str] = None
    escalate_to: Optional[str] = None
    archive: Optional[bool] = None
    snooze_hours: Optional[int] = None
```

### Reward

```python
class Reward(BaseModel):
    value: float            # Clipped to [-1.0, +1.0]
    components: Dict[str, float]
    cumulative: float
```

### EnvironmentState

```python
class EnvironmentState(BaseModel):
    task_id: str
    step: int
    done: bool
    score: float
    inbox_size: int
    processed: int
    action_history: List[Dict[str, Any]]
    seed: int
```

### Internal State Dict

The `EmailTriageEnv` maintains an internal `_state` dict (not exposed directly) with:

```python
{
    'task_id': str,
    'step': int,
    'done': bool,
    'score': float,
    'inbox': List[dict],       # EmailItem dicts still to process
    'processed': List[dict],   # Processed email dicts with action annotations
    'action_history': List[dict],
    'seed': int,
    'last_action_result': Optional[str],
    'last_action_error': Optional[str],
}
```

Processed email dicts carry additional annotation fields: `assigned_category`, `reply_sent` (bool), `escalated` (bool).

### Email Dataset Schema

Each entry in `app/data/emails.json`:

```json
{
  "id": "e001",
  "subject": "URGENT: Server down in prod",
  "sender": "alerts@infra.company.com",
  "body": "...",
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

Minimum distribution: 8 urgent, 12 action_needed, 15 info, 10 newsletter, 5 spam (50 total).

---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Reward value is always clipped

*For any* action applied to any valid environment state, the `value` field of the returned `Reward` object shall always be in the range `[−1.0, +1.0]`.

**Validates: Requirements 4.11**

---

### Property 2: Cumulative reward equals sum of step rewards

*For any* sequence of steps in an episode, the `cumulative` field of the `Reward` returned at step N shall equal the sum of all `value` fields returned at steps 1 through N.

**Validates: Requirements 4.12**

---

### Property 3: Correct classification yields +0.20 component

*For any* email in the dataset and any episode state, when the agent submits a `classify` action whose `category` matches the email's ground-truth category, the `components` dict of the returned `Reward` shall contain `correct_classify: 0.20`.

**Validates: Requirements 4.1**

---

### Property 4: Wrong classification yields −0.15 component

*For any* email in the dataset and any episode state, when the agent submits a `classify` action whose `category` does not match the email's ground-truth category, the `components` dict shall contain `wrong_classify: -0.15`.

**Validates: Requirements 4.2**

---

### Property 5: Reply reward reflects keyword coverage

*For any* email with ground-truth `reply_keywords` and a reply body of valid length (2–500 words), if the reply contains all keywords the `good_reply` component shall be `0.30`; if it contains at least one but not all keywords the component shall be `0.15`.

**Validates: Requirements 4.3, 4.4**

---

### Property 6: Bad reply yields −0.20 component

*For any* reply action whose `reply_body` contains fewer than 2 words or more than 500 words, the `components` dict shall contain `bad_reply: -0.20`.

**Validates: Requirements 4.5**

---

### Property 7: Escalation reward matches urgency

*For any* email, escalating it shall yield `escalate_urgent: 0.25` if its ground-truth `priority_hint` is `urgent`, and `false_escalate: -0.20` otherwise.

**Validates: Requirements 4.6, 4.7**

---

### Property 8: Noop penalty after threshold

*For any* episode, submitting more than 3 consecutive `noop` actions shall result in a `noop_penalty: -0.10` component for each noop beyond the third. Submitting a non-noop action resets the consecutive count.

**Validates: Requirements 4.9**

---

### Property 9: Invalid action sets error and applies penalty

*For any* action with a missing required field or an invalid `category` value, the next `Observation` shall have `last_action_error` set to a non-null string, the `Reward` shall include `invalid_action: -0.10`, and no HTTP error shall be raised.

**Validates: Requirements 3.9, 4.10**

---

### Property 10: Action round-trip serialisation

*For any* valid `Action` object, serialising it to JSON and then deserialising it shall produce an object equal to the original.

**Validates: Requirements 11.1, 11.3**

---

### Property 11: Observation round-trip serialisation

*For any* valid `Observation` object, serialising it to JSON and then deserialising it shall produce an object equal to the original.

**Validates: Requirements 11.2, 11.4**

---

### Property 12: Reset determinism

*For any* `task_id` and `seed`, calling `reset()` twice with the same arguments shall produce `Observation` objects with identical `inbox` contents (same email ids in the same order).

**Validates: Requirements 5.7**

---

### Property 13: Reset discards previous state

*For any* episode that has been partially or fully played, calling `reset()` shall return an `Observation` with `step_number = 0`, `processed_count = 0`, and `last_action_error = None`, regardless of prior episode state.

**Validates: Requirements 5.2**

---

### Property 14: Done condition

*For any* episode, `done` shall be `True` if and only if `step_number >= 30` or `len(inbox) == 0` after the step is applied.

**Validates: Requirements 5.4**

---

### Property 15: state() is read-only (idempotent)

*For any* environment state, calling `state()` multiple times in succession shall return equivalent `EnvironmentState` objects and shall not modify any internal state.

**Validates: Requirements 5.6**

---

### Property 16: Grader range invariant

*For any* valid episode state and ground-truth dict, all three graders (`EasyTask`, `MediumTask`, `HardTask`) shall return a value in `[0.0, 1.0]`.

**Validates: Requirements 6.8**

---

### Property 17: Grader determinism

*For any* valid episode state and ground-truth dict, calling any grader multiple times with the same inputs shall always return the same score.

**Validates: Requirements 6.7**

---

### Property 18: bulk_classify applies to all unclassified emails

*For any* inbox containing a mix of classified and unclassified emails, submitting a `bulk_classify` action with a valid `category` shall assign that category to every previously unclassified email and leave already-classified emails unchanged.

**Validates: Requirements 3.6**

---

### Property 19: Dataset ground-truth schema completeness

*For all* emails in `app/data/emails.json`, the `ground_truth` object shall contain `category` (str), `requires_reply` (bool), `requires_escalation` (bool), and `reply_keywords` (list of str), and the `timestamp` field shall be a valid ISO-8601 string.

**Validates: Requirements 7.4, 7.5**

---

### Property 20: snooze_hours range validation

*For any* `snooze` action, values of `snooze_hours` outside the range `[1, 72]` shall be treated as invalid (setting `last_action_error` and applying the `invalid_action` penalty), while values within `[1, 72]` shall be accepted.

**Validates: Requirements 3.5**

---

## Error Handling

### Action Validation Errors

Invalid actions must never raise HTTP errors. Instead:
1. Set `last_action_error` on the next `Observation` with a descriptive message
2. Apply `invalid_action: -0.10` reward component
3. Do not modify inbox or processed state for that step

Validation checks (in order):
- `action_type` not in the 8 valid values → error
- Required field missing for the given `action_type` → error
- `category` not in the 5 valid values → error
- `snooze_hours` outside `[1, 72]` → error
- `email_id` not found in current inbox → error

### Episode State Errors

- Calling `step()` after `done = True` raises `RuntimeError("Episode is done. Call reset() first.")`
- Calling `step()` before any `reset()` raises `RuntimeError("No active episode. Call reset() first.")`

### Dataset Loading Errors

- If `app/data/emails.json` is missing or malformed, the application raises at startup (fail-fast)
- If the dataset has fewer than the required emails for a task, `reset()` raises `ValueError`

### HTTP Error Responses

| Scenario | HTTP Status | Detail |
|---|---|---|
| Pydantic validation failure on request body | 422 | FastAPI default |
| Internal server error | 500 | Generic message, no stack trace in production |

### Grader Edge Cases

- Zero-denominator sub-components (e.g., no urgent emails in episode) default to `1.0` (fully satisfied)
- Empty processed list returns `0.0`
- All graders are pure functions with no side effects

---

## Testing Strategy

### Dual Testing Approach

Both unit tests and property-based tests are required. They are complementary:
- Unit tests verify specific examples, edge cases, and integration points
- Property tests verify universal invariants across randomly generated inputs

### Property-Based Testing Library

Use **Hypothesis** (Python) for all property-based tests. Configure each test with `@settings(max_examples=100)` minimum.

Each property test must be tagged with a comment referencing the design property:
```python
# Feature: openenv-email-triage, Property 1: Reward value is always clipped
```

### Test Files

**`tests/test_models.py`** — Unit tests for Pydantic models
- Valid inputs accepted for all 5 models
- Missing required fields raise `ValidationError`
- Invalid field types raise `ValidationError`
- Optional fields default correctly

**`tests/test_environment.py`** — Unit + property tests for environment lifecycle
- `reset()` returns correct Observation shape (unit)
- `step()` after `done=True` raises RuntimeError (unit)
- `state()` returns correct EnvironmentState shape (unit)
- Property 12: Reset determinism (PBT)
- Property 13: Reset discards previous state (PBT)
- Property 14: Done condition (PBT)
- Property 15: state() is idempotent (PBT)
- Property 9: Invalid action handling (PBT)
- Property 18: bulk_classify applies to all unclassified (PBT)

**`tests/test_graders.py`** — Unit + property tests for graders and reward
- Property 16: Grader range invariant (PBT)
- Property 17: Grader determinism (PBT)
- Property 1: Reward clipping (PBT)
- Property 2: Cumulative reward sum (PBT)
- Property 3/4: Classification reward components (PBT)
- Property 5/6: Reply reward components (PBT)
- Property 7: Escalation reward (PBT)
- Property 8: Noop penalty threshold (PBT)
- Grader returns 0.0 for empty processed list (unit, edge case)
- Grader returns 1.0 for zero-denominator sub-components (unit, edge case)

**`tests/test_serialisation.py`** — Property tests for round-trip serialisation
- Property 10: Action round-trip (PBT)
- Property 11: Observation round-trip (PBT)

### Property Test Configuration

```python
from hypothesis import given, settings, strategies as st

@settings(max_examples=100)
@given(...)
def test_reward_clipped(...):
    # Feature: openenv-email-triage, Property 1: Reward value is always clipped
    ...
```

### Unit Test Balance

Unit tests focus on:
- Specific examples that demonstrate correct behavior (e.g., a known email classified correctly)
- Integration points (e.g., FastAPI endpoint returns correct HTTP status)
- Edge cases that are hard to hit with random generation (e.g., exactly 3 consecutive noops vs 4)
- Error conditions (e.g., step after done)

Avoid writing unit tests for things already covered by property tests — property tests provide broader coverage with less code.

### Running Tests

```bash
pytest tests/ -v
```

All tests must pass before deployment. The test suite should complete in under 60 seconds.
