# Implementation Plan: OpenEnv Email Triage Environment

## Overview

Implement the OpenEnv Email Triage Environment as a FastAPI application inside a Docker container. Tasks are ordered so foundational pieces (models, dataset, environment core) are built before dependent layers (reward, graders, HTTP API, tests, Docker, inference script).

## Tasks

- [x] 1. Project scaffold and Pydantic models
  - Create the directory structure: `app/`, `app/data/`, `tests/`
  - Create `app/models.py` with all five Pydantic v2 models: `EmailItem`, `Observation`, `Action`, `Reward`, `EnvironmentState`
  - Create `app/__init__.py` and `tests/__init__.py` (empty)
  - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5_

  - [ ]* 1.1 Write unit tests for Pydantic models (`tests/test_models.py`)
    - Test valid inputs accepted for all five models
    - Test missing required fields raise `ValidationError`
    - Test invalid field types raise `ValidationError`
    - Test optional fields default correctly
    - _Requirements: 12.1_

  - [ ]* 1.2 Write property test for Action round-trip serialisation
    - **Property 10: Action round-trip serialisation**
    - **Validates: Requirements 11.1, 11.3**

  - [ ]* 1.3 Write property test for Observation round-trip serialisation
    - **Property 11: Observation round-trip serialisation**
    - **Validates: Requirements 11.2, 11.4**

- [x] 2. Synthetic email dataset
  - Create `app/data/emails.json` with at least 50 emails
  - Distribution: ≥8 urgent, ≥12 action_needed, ≥15 info, ≥10 newsletter, ≥5 spam
  - Each entry must include `ground_truth` with `category`, `requires_reply`, `requires_escalation`, `reply_keywords`
  - All `timestamp` fields must be valid ISO-8601 strings
  - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5_

  - [ ]* 2.1 Write property test for dataset ground-truth schema completeness
    - **Property 19: Dataset ground-truth schema completeness**
    - **Validates: Requirements 7.4, 7.5**

- [x] 3. Task registry (`app/tasks.py`)
  - Define `TaskConfig` dataclass with `task_id`, `difficulty`, `email_count`, `goal`, and `grader`
  - Implement `EasyGrader`, `MediumGrader`, `HardGrader` as pure functions
    - `EasyGrader`: `correct / 10`, rounded to 4 decimal places
    - `MediumGrader`: `0.40*cls + 0.35*reply + 0.25*esc`, rounded to 4 decimal places
    - `HardGrader`: `0.30*cls + 0.25*reply + 0.20*esc + 0.15*efficiency + 0.10*inbox_zero`, rounded to 4 decimal places
    - Zero-denominator sub-components default to `1.0`; empty processed list returns `0.0`
  - Register `TASK_REGISTRY` dict mapping `task_easy`, `task_medium`, `task_hard` to their configs
  - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 6.6_

  - [ ]* 3.1 Write unit tests for graders (`tests/test_graders.py`)
    - Test each grader returns `0.0` for empty processed list
    - Test each grader returns `1.0` for zero-denominator sub-components
    - _Requirements: 12.3_

  - [ ]* 3.2 Write property test for grader range invariant
    - **Property 16: Grader range invariant**
    - **Validates: Requirements 6.8**

  - [ ]* 3.3 Write property test for grader determinism
    - **Property 17: Grader determinism**
    - **Validates: Requirements 6.7**

- [x] 4. Reward calculator (`app/reward.py`)
  - Implement `RewardCalculator` class with `reset()` and `calculate(action, email_gt, inbox_empty, consecutive_noops)` methods
  - Implement all reward components per the reward table: `correct_classify`, `wrong_classify`, `good_reply`, `bad_reply`, `escalate_urgent`, `false_escalate`, `inbox_zero_bonus`, `noop_penalty`, `invalid_action`
  - Clip step `value` to `[-1.0, +1.0]`
  - Track and return `cumulative` reward across the episode
  - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9, 4.10, 4.11, 4.12_

  - [ ]* 4.1 Write property test for reward clipping
    - **Property 1: Reward value is always clipped**
    - **Validates: Requirements 4.11**

  - [ ]* 4.2 Write property test for cumulative reward sum
    - **Property 2: Cumulative reward equals sum of step rewards**
    - **Validates: Requirements 4.12**

  - [ ]* 4.3 Write property test for correct classification reward
    - **Property 3: Correct classification yields +0.20 component**
    - **Validates: Requirements 4.1**

  - [ ]* 4.4 Write property test for wrong classification reward
    - **Property 4: Wrong classification yields −0.15 component**
    - **Validates: Requirements 4.2**

  - [ ]* 4.5 Write property test for reply reward keyword coverage
    - **Property 5: Reply reward reflects keyword coverage**
    - **Validates: Requirements 4.3, 4.4**

  - [ ]* 4.6 Write property test for bad reply penalty
    - **Property 6: Bad reply yields −0.20 component**
    - **Validates: Requirements 4.5**

  - [ ]* 4.7 Write property test for escalation reward
    - **Property 7: Escalation reward matches urgency**
    - **Validates: Requirements 4.6, 4.7**

  - [ ]* 4.8 Write property test for noop penalty threshold
    - **Property 8: Noop penalty after threshold**
    - **Validates: Requirements 4.9**

- [x] 5. Checkpoint — Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 6. Core environment (`app/environment.py`)
  - Implement `EmailTriageEnv` class with `reset(task_id, seed)`, `step(action)`, and `state()` methods
  - `reset()`: load task config, seed RNG, sample emails, initialise `_state`, return `Observation`
  - `step()`: validate action, apply action via `_apply_action()`, call `RewardCalculator`, check done condition (`step >= 30` or `inbox empty`), return `(obs, reward, done, info)`
  - `state()`: return `EnvironmentState` without mutating `_state`
  - Raise `RuntimeError` when `step()` is called before `reset()` or after `done=True`
  - Implement all eight action handlers: `classify`, `bulk_classify`, `reply`, `request_info`, `escalate`, `archive`, `snooze`, `noop`
  - Invalid actions set `last_action_error` and apply `invalid_action` penalty without modifying inbox
  - _Requirements: 3.1–3.9, 5.1–5.7_

  - [ ]* 6.1 Write unit tests for environment lifecycle (`tests/test_environment.py`)
    - Test `reset()` returns correct `Observation` shape
    - Test `step()` after `done=True` raises `RuntimeError`
    - Test `step()` before `reset()` raises `RuntimeError`
    - Test `state()` returns correct `EnvironmentState` shape
    - _Requirements: 12.2_

  - [ ]* 6.2 Write property test for reset determinism
    - **Property 12: Reset determinism**
    - **Validates: Requirements 5.7**

  - [ ]* 6.3 Write property test for reset discards previous state
    - **Property 13: Reset discards previous state**
    - **Validates: Requirements 5.2**

  - [ ]* 6.4 Write property test for done condition
    - **Property 14: Done condition**
    - **Validates: Requirements 5.4**

  - [ ]* 6.5 Write property test for state() idempotency
    - **Property 15: state() is read-only (idempotent)**
    - **Validates: Requirements 5.6**

  - [ ]* 6.6 Write property test for invalid action handling
    - **Property 9: Invalid action sets error and applies penalty**
    - **Validates: Requirements 3.9, 4.10**

  - [ ]* 6.7 Write property test for bulk_classify
    - **Property 18: bulk_classify applies to all unclassified emails**
    - **Validates: Requirements 3.6**

  - [ ]* 6.8 Write property test for snooze_hours range validation
    - **Property 20: snooze_hours range validation**
    - **Validates: Requirements 3.5**

- [x] 7. Checkpoint — Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 8. FastAPI application (`app/main.py`)
  - Create FastAPI app instance and load `EmailTriageEnv` as a module-level singleton
  - Implement `POST /reset` — call `env.reset(task_id, seed)`, return `Observation`
  - Implement `POST /step` — call `env.step(action)`, return `StepResponse` with `observation`, `reward`, `done`, `info`
  - Implement `GET /state` — call `env.state()`, return `EnvironmentState`
  - Implement `GET /health` — return `{"status": "ok", "environment": "email-triage-env"}` with HTTP 200
  - Bind to `host="0.0.0.0"`, `port=7860`
  - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5, 8.6_

- [x] 9. OpenEnv manifest (`openenv.yaml`)
  - Create `openenv.yaml` at the repository root
  - Declare `name`, `version`, `description`, `tags` (including `openenv`), `api_version`, `tasks`, and `endpoints`
  - List tasks `task_easy` (easy), `task_medium` (medium), `task_hard` (hard)
  - Declare endpoints `POST /reset`, `POST /step`, `GET /state`
  - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5_

- [x] 10. Containerisation
  - Create `requirements.txt` with pinned versions for `fastapi`, `uvicorn`, `pydantic`, `hypothesis`, `pytest`, `openai`
  - Create `Dockerfile` at the repository root using `python:3.11-slim`
  - `EXPOSE 7860`, `CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]`
  - Add `HEALTHCHECK` calling `GET /health` every 30 seconds with a 10-second timeout
  - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5, 9.6_

- [x] 11. Inference baseline script (`inference.py`)
  - Create `inference.py` at the repository root
  - Read `API_BASE_URL`, `MODEL_NAME`, `HF_TOKEN`, and `ENV_BASE_URL` (default `http://localhost:7860`) from environment variables
  - Use the OpenAI Python client for all LLM calls
  - Run all three tasks sequentially, print per-task cumulative reward
  - Parse LLM output as JSON; fall back to `noop` on parse failure without raising
  - _Requirements: 10.1, 10.2, 10.3, 10.4, 10.5, 10.6_

- [x] 12. Final checkpoint — Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for a faster MVP
- Each task references specific requirements for traceability
- Property tests use Hypothesis with `@settings(max_examples=100)` and must be tagged with the property number comment
- Ground-truth data must never appear in any API response
- All graders are pure functions with no side effects
