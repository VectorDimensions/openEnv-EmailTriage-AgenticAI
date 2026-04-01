# Requirements Document

## Introduction

OpenEnv: Email Triage Environment is an OpenEnv-compliant reinforcement learning environment where an AI agent processes a realistic email inbox. The agent classifies messages, drafts replies, escalates urgent items, and achieves inbox zero across three difficulty levels. The environment is deployed as a FastAPI application on Hugging Face Spaces via Docker, exposing a standard OpenEnv HTTP API (`/reset`, `/step`, `/state`).

## Glossary

- **Environment**: The `EmailTriageEnv` class managing all episode state and transitions
- **Agent**: The external RL agent or inference script interacting with the Environment via HTTP
- **Episode**: A single run from `reset()` to termination (done=True)
- **Inbox**: The list of unprocessed `EmailItem` objects visible to the Agent in each Observation
- **EmailItem**: A single email with id, subject, sender, body, timestamp, priority_hint, and optional thread_id
- **Observation**: The structured JSON payload returned after each `reset()` or `step()` call
- **Action**: A single JSON object the Agent submits per step, specifying `action_type` and relevant fields
- **Reward**: The step-level scalar signal plus a breakdown of components and cumulative total
- **EnvironmentState**: A summary of current episode metadata returned by `GET /state`
- **Ground_Truth**: Per-email labels (category, priority_hint, reply_keywords) stored server-side, never exposed to the Agent
- **Grader**: A deterministic function that maps episode state and ground truth to a float in [0.0, 1.0]
- **Task**: A named configuration (email count, goal, grader) registered in `TASK_REGISTRY`
- **RewardCalculator**: The stateful class that computes per-step reward components and tracks cumulative reward
- **OpenEnv_Manifest**: The `openenv.yaml` file at the repository root that passes `openenv validate`
- **HF_Space**: The Hugging Face Docker Space hosting the Environment on port 7860

---

## Requirements

### Requirement 1: OpenEnv Manifest

**User Story:** As a hackathon judge, I want a valid `openenv.yaml` manifest at the repository root, so that the automated judging pipeline can discover and validate the environment.

#### Acceptance Criteria

1. THE OpenEnv_Manifest SHALL declare `name`, `version`, `description`, `tags`, `api_version`, `tasks`, and `endpoints` fields.
2. THE OpenEnv_Manifest SHALL list exactly three tasks with ids `task_easy`, `task_medium`, and `task_hard` and corresponding difficulty values `easy`, `medium`, and `hard`.
3. THE OpenEnv_Manifest SHALL declare endpoints `POST /reset`, `POST /step`, and `GET /state`.
4. WHEN `openenv validate` is run against the OpenEnv_Manifest, THE OpenEnv_Manifest SHALL produce a passing result with no errors.
5. THE OpenEnv_Manifest SHALL include the `openenv` tag so the HF_Space is discoverable by the judging pipeline.

---

### Requirement 2: Pydantic Data Models

**User Story:** As a developer integrating with the Environment, I want all API payloads typed with Pydantic models, so that field names and types are enforced at the boundary and the OpenEnv validator passes.

#### Acceptance Criteria

1. THE Environment SHALL define an `EmailItem` model with fields: `id` (str), `subject` (str), `sender` (str), `body` (str), `timestamp` (str, ISO-8601), `priority_hint` (str), and optional `thread_id` (str).
2. THE Environment SHALL define an `Observation` model with fields: `task_id`, `goal`, `inbox` (List[EmailItem]), `processed_count` (int), `total_count` (int), `step_number` (int), optional `last_action_result` (str), optional `last_action_error` (str), and `context` (Dict).
3. THE Environment SHALL define an `Action` model with required field `action_type` (str) and optional fields: `email_id`, `category`, `reply_body`, `escalate_to`, `archive` (bool), `snooze_hours` (int).
4. THE Environment SHALL define a `Reward` model with fields: `value` (float), `components` (Dict[str, float]), and `cumulative` (float).
5. THE Environment SHALL define an `EnvironmentState` model with fields: `task_id`, `step` (int), `done` (bool), `score` (float), `inbox_size` (int), `processed` (int), `action_history` (List[Dict]), and `seed` (int).

---

### Requirement 3: Action Space

**User Story:** As an RL agent, I want a well-defined discrete action space, so that I know exactly which actions are valid and what fields each requires.

#### Acceptance Criteria

1. THE Environment SHALL accept exactly eight `action_type` values: `classify`, `reply`, `escalate`, `archive`, `snooze`, `bulk_classify`, `request_info`, and `noop`.
2. WHEN the Agent submits a `classify` action, THE Environment SHALL require `email_id` and `category` fields.
3. WHEN the Agent submits a `reply` action, THE Environment SHALL require `email_id` and `reply_body` fields.
4. WHEN the Agent submits an `escalate` action, THE Environment SHALL require `email_id` and `escalate_to` fields.
5. WHEN the Agent submits a `snooze` action, THE Environment SHALL require `email_id` and `snooze_hours` (integer between 1 and 72 inclusive).
6. WHEN the Agent submits a `bulk_classify` action, THE Environment SHALL require a `category` field and apply it to all unclassified emails in the Inbox.
7. WHEN the Agent submits a `request_info` action, THE Environment SHALL require `email_id` and `reply_body` fields.
8. THE Environment SHALL accept exactly five valid `category` values: `spam`, `urgent`, `info`, `action_needed`, and `newsletter`.
9. IF the Agent submits an action with a missing required field or an invalid `category` value, THEN THE Environment SHALL set `last_action_error` in the next Observation and apply a reward penalty of −0.10 without raising an HTTP error.

---

### Requirement 4: Reward Function

**User Story:** As an RL researcher, I want a dense, multi-component reward signal, so that the Agent receives informative feedback at every step rather than only at episode end.

#### Acceptance Criteria

1. WHEN the Agent correctly classifies an email matching the Ground_Truth category, THE RewardCalculator SHALL add +0.20 to the step reward under component `correct_classify`.
2. WHEN the Agent classifies an email with a category that does not match the Ground_Truth, THE RewardCalculator SHALL add −0.15 to the step reward under component `wrong_classify`.
3. WHEN the Agent submits a `reply` action whose `reply_body` contains all Ground_Truth `reply_keywords` for that email, THE RewardCalculator SHALL add +0.30 under component `good_reply`.
4. WHEN the Agent submits a `reply` action whose `reply_body` contains at least one but not all Ground_Truth `reply_keywords`, THE RewardCalculator SHALL add +0.15 under component `good_reply`.
5. WHEN the Agent submits a `reply` action whose `reply_body` has fewer than 2 words or more than 500 words, THE RewardCalculator SHALL add −0.20 under component `bad_reply`.
6. WHEN the Agent escalates an email whose Ground_Truth `priority_hint` is `urgent`, THE RewardCalculator SHALL add +0.25 under component `escalate_urgent`.
7. WHEN the Agent escalates an email whose Ground_Truth `priority_hint` is not `urgent`, THE RewardCalculator SHALL add −0.20 under component `false_escalate`.
8. WHEN all emails in the episode are processed, THE RewardCalculator SHALL add +0.50 under component `inbox_zero_bonus`.
9. WHEN the Agent submits a `noop` action and the consecutive noop count exceeds 3, THE RewardCalculator SHALL add −0.10 under component `noop_penalty`.
10. WHEN the Agent submits an invalid action, THE RewardCalculator SHALL add −0.10 under component `invalid_action`.
11. THE RewardCalculator SHALL clip the step-level `value` to the range [−1.0, +1.0] before returning the Reward.
12. THE RewardCalculator SHALL track and return the running `cumulative` reward across all steps in the episode.

---

### Requirement 5: Core Environment Lifecycle

**User Story:** As an RL framework, I want standard `reset()`, `step()`, and `state()` operations, so that I can run reproducible episodes and collect trajectories.

#### Acceptance Criteria

1. WHEN `reset()` is called with a `task_id` and `seed`, THE Environment SHALL initialise a new episode, sample the correct number of emails using the seed for determinism, and return an Observation.
2. WHEN `reset()` is called, THE Environment SHALL discard all state from any previous episode including action history, processed list, and RewardCalculator state.
3. WHEN `step()` is called with a valid Action, THE Environment SHALL apply the action, increment the step counter, compute the Reward, and return the updated Observation, Reward, done flag, and an info dict.
4. WHEN `step()` is called and the step count reaches 30 or the Inbox is empty, THE Environment SHALL set `done` to True.
5. IF `step()` is called after `done` is True, THEN THE Environment SHALL raise a RuntimeError.
6. WHEN `state()` is called, THE Environment SHALL return an EnvironmentState reflecting the current episode metadata without modifying any state.
7. WHEN `reset()` is called with the same `task_id` and `seed`, THE Environment SHALL produce identical episode trajectories (determinism guarantee).

---

### Requirement 6: Task Definitions and Graders

**User Story:** As a hackathon judge, I want three tasks with deterministic graders returning scores in [0.0, 1.0], so that I can objectively compare agent performance across difficulty levels.

#### Acceptance Criteria

1. THE Environment SHALL register exactly three tasks: `task_easy` (10 emails, classify only), `task_medium` (15 emails, classify + reply + escalate), and `task_hard` (25 emails, inbox zero in 30 steps).
2. WHEN the `task_easy` Grader is called, THE Grader SHALL return `correctly_classified / 10` rounded to 4 decimal places.
3. WHEN the `task_medium` Grader is called, THE Grader SHALL return `0.40 * (correct_classifications / 15) + 0.35 * (good_replies / action_needed_count) + 0.25 * (escalated_urgent / urgent_count)` rounded to 4 decimal places.
4. WHEN the `task_hard` Grader is called, THE Grader SHALL return `0.30 * classification_accuracy + 0.25 * reply_quality + 0.20 * escalation_accuracy + 0.15 * efficiency_score + 0.10 * inbox_zero_bonus` rounded to 4 decimal places.
5. THE Grader SHALL return 0.0 when no emails have been processed.
6. THE Grader SHALL return 1.0 when the denominator of a sub-component is zero (treating an absent category as fully satisfied).
7. FOR ALL valid episode states and ground truth inputs, THE Grader SHALL return the same score when called multiple times with the same inputs (determinism property).
8. FOR ALL valid episode states, THE Grader SHALL return a value in the range [0.0, 1.0].

---

### Requirement 7: Synthetic Email Dataset

**User Story:** As an RL researcher, I want a realistic synthetic email dataset with ground-truth labels, so that the Environment can present varied, meaningful episodes.

#### Acceptance Criteria

1. THE Environment SHALL load at least 50 emails from `app/data/emails.json` at startup.
2. THE Dataset SHALL contain at least 8 emails with `priority_hint` of `urgent`, 12 with category `action_needed`, 15 with category `info`, 10 with category `newsletter`, and 5 with category `spam`.
3. WHEN the hard task samples 25 emails, THE Dataset SHALL guarantee at least 2 `urgent` emails appear so the escalation grader functions correctly.
4. THE Dataset SHALL include a `ground_truth` object per email containing `category`, `requires_reply` (bool), `requires_escalation` (bool), and `reply_keywords` (list of strings).
5. THE Dataset SHALL use ISO-8601 formatted `timestamp` values for all emails.

---

### Requirement 8: FastAPI HTTP Interface

**User Story:** As an OpenEnv client, I want a standard HTTP API on port 7860, so that I can interact with the Environment using the OpenEnv protocol.

#### Acceptance Criteria

1. THE Environment SHALL expose `POST /reset` accepting a JSON body with `task_id` (str, default `task_easy`) and `seed` (int, default 42), returning an Observation.
2. THE Environment SHALL expose `POST /step` accepting an Action JSON body and returning a StepResponse containing `observation`, `reward`, `done`, and `info`.
3. THE Environment SHALL expose `GET /state` returning an EnvironmentState.
4. THE Environment SHALL expose `GET /health` returning `{"status": "ok", "environment": "email-triage-env"}`.
5. THE Environment SHALL listen on host `0.0.0.0` and port `7860`.
6. WHEN the `/health` endpoint is called, THE Environment SHALL return HTTP 200.

---

### Requirement 9: Containerisation and Deployment

**User Story:** As a hackathon judge, I want the environment to build and run from a Dockerfile targeting port 7860, so that it can be deployed as a Hugging Face Docker Space.

#### Acceptance Criteria

1. THE Environment SHALL include a `Dockerfile` at the repository root that builds a runnable image from `python:3.11-slim`.
2. THE Dockerfile SHALL expose port 7860 and start the application with `uvicorn app.main:app --host 0.0.0.0 --port 7860`.
3. THE Dockerfile SHALL include a HEALTHCHECK that calls `GET /health` every 30 seconds with a 10-second timeout.
4. WHEN `docker build` is run against the repository, THE build SHALL complete without errors.
5. WHEN `docker run -p 7860:7860` is executed, THE Environment SHALL respond to `GET /health` with HTTP 200.
6. THE Environment SHALL include a `requirements.txt` listing all runtime dependencies with pinned versions.

---

### Requirement 10: Inference Baseline Script

**User Story:** As a hackathon judge, I want a reproducible `inference.py` at the repository root, so that I can verify the environment works end-to-end with an LLM agent.

#### Acceptance Criteria

1. THE inference script SHALL be named `inference.py` and placed at the repository root.
2. THE inference script SHALL read all credentials from environment variables: `API_BASE_URL`, `MODEL_NAME`, `HF_TOKEN`, and optionally `ENV_BASE_URL` (defaulting to `http://localhost:7860`).
3. THE inference script SHALL use the OpenAI Python client exclusively for LLM calls.
4. THE inference script SHALL run all three tasks (`task_easy`, `task_medium`, `task_hard`) sequentially and print per-task cumulative reward.
5. WHEN run to completion, THE inference script SHALL finish within 10 minutes.
6. THE inference script SHALL parse LLM output as JSON and fall back to a `noop` action on parse failure without raising an unhandled exception.

---

### Requirement 11: Parser and Serialiser Round-Trip

**User Story:** As a developer, I want all JSON serialisation and deserialisation to be lossless, so that action payloads and observation payloads survive a round-trip without data corruption.

#### Acceptance Criteria

1. WHEN an `Action` object is serialised to JSON and then deserialised, THE Environment SHALL produce an equivalent `Action` object.
2. WHEN an `Observation` object is serialised to JSON and then deserialised, THE Environment SHALL produce an equivalent `Observation` object.
3. FOR ALL valid `Action` objects, parsing then serialising then parsing SHALL produce an equivalent object (round-trip property).
4. FOR ALL valid `Observation` objects, parsing then serialising then parsing SHALL produce an equivalent object (round-trip property).

---

### Requirement 12: Test Coverage

**User Story:** As a developer, I want automated tests for models, environment logic, and graders, so that regressions are caught before deployment.

#### Acceptance Criteria

1. THE test suite SHALL include tests in `tests/test_models.py` verifying that all Pydantic models accept valid inputs and reject invalid inputs.
2. THE test suite SHALL include tests in `tests/test_environment.py` verifying `reset()`, `step()`, and `state()` behaviour including the done condition and determinism.
3. THE test suite SHALL include tests in `tests/test_graders.py` verifying that each Grader returns a value in [0.0, 1.0] and that the same inputs always produce the same output.
4. WHEN `pytest` is run from the repository root, THE test suite SHALL complete without failures.
