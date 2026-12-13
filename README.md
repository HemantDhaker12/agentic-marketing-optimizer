# Agentic Marketing Budget Optimizer

An end-to-end, multimodal tool-calling AI agent and independent deterministic evaluation framework for marketing budget allocation, creative analysis, and A/B experiment design under strict temporal cutoffs (`as_of`) and business constraints.

Originally built for **HackerRank Orchestrate (December 2026)** and packaged here as a clean, standalone portfolio repository with a self-contained synthetic demonstration dataset (`demo_dataset/`). Competition datasets, private logs, and credentials are intentionally excluded.

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Project Architecture](#project-architecture)
3. [Hybrid Deterministic & LLM-Based Approach](#hybrid-deterministic--llm-based-approach)
4. [Dynamic Tool Calling](#dynamic-tool-calling)
5. [Budget Optimization](#budget-optimization)
6. [Multimodal Creative Analysis](#multimodal-creative-analysis)
7. [A/B Testing & Experiment Feasibility](#ab-testing--experiment-feasibility)
8. [Validation & Bounded Self-Correction](#validation--bounded-self-correction)
9. [Provider Failover & Checkpointing](#provider-failover--checkpointing)
10. [Documented Execution Results](#documented-execution-results)
11. [Technology Stack](#technology-stack)
12. [Installation & Usage](#installation--usage)
13. [Project Limitations](#project-limitations)

---

## Problem Statement

Given multi-campaign marketing performance archives (8 relational SQLite databases, markdown campaign briefs, creative images/carousels/videos, and natural-language client requests), decide how to allocate each client's remaining budget across eligible `(ad_variant, scope)` placements while:

- Enforcing strict point-in-time `as_of` temporal cutoffs across deliveries, outcome revisions, secondary reporting windows, spending limits, and A/B experiments (never leaking post-cutoff data).
- Protecting secondary metric guardrails (e.g., `uninstall_rate <= 10%`, `churn_rate <= 15%`) using exact integer-ratio arithmetic.
- Respecting shared market/scope caps, ad-level caps, zero remaining capacity, ineligible scopes, pending/unavailable outcomes, and peer-ad exclusions.
- Extracting natural-language business rules (signed contribution overrides, incentive costs, indivisible booking quotes, creative placement requirements) with verbatim evidence provenance.
- Inspecting actual JPG/carousel/MP4 visual assets when creative or playback-window details affect funding or testing decisions.
- Analyzing completed A/B tests and evaluating proposed follow-up experiments for budget and decision-deadline feasibility.

---

## Project Architecture

```mermaid
flowchart TD
    IN["Inputs: Requests CSV, Briefs Markdown, 8 SQLite DBs, Media Assets"] --> DE["DataEngine (as_of Temporal Isolation and Latest Snapshot Selection)"]
    DE --> TOOLS["Deterministic Engines: MetricEngine, BudgetOptimizer, ComparisonTools"]
    DE --> CE["CreativeEngine (OpenCV Frame Extraction, Pillow Resize/Contact Sheets, SHA-256 Asset Cache)"]
    TOOLS --> PKT["Compact Deduplicated Evidence Packet + Pre-Analyzed A/B and Baseline Allocation"]
    CE --> AGENT["CampaignAgent (Dynamic Pruned Tool Calling + NL Rule Extraction)"]
    PKT --> AGENT
    AGENT <-->|"LLMClient: QuotaTracker, RateLimitPacer, Free-Tier Failover"| PROVIDERS["Providers: Gemini and Groq (Paid Fallback Blocked)"]
    AGENT --> VAL["Pre-Output Validator, Factual Audit, Bounded Self-Correction (max 2 retries) or Conservative Fallback"]
    VAL --> RUNNER["BatchRunner (Per-Case Checkpoints, Resume, Atomic CSV and Trace Writer)"]
    RUNNER --> OUT["Outputs: output.csv, Per-Case JSON Traces, usage_report.md"]
    OUT --> EVAL["Independent 7-Dimension Evaluator (code/evaluation/main.py) -> evaluation.md"]
    DE -.->|"Independent Ground-Truth Verification"| EVAL
```

---

## Hybrid Deterministic & LLM-Based Approach

The system separates **verifiable arithmetic & constraint solving** from **semantic reasoning & synthesis**:

| Layer | Responsibility | Implementation |
| --- | --- | --- |
| **Deterministic Foundation** | `as_of` filtering, latest snapshot selection (never summing revisions), `Decimal` threshold checks, multi-delivery numerator/denominator pooling, constrained budget optimization, A/B arm aggregation, test cost/deadline math, schema assembly | [`code/data_engine.py`](code/data_engine.py), [`code/metric_engine.py`](code/metric_engine.py), [`code/optimizer.py`](code/optimizer.py), [`code/comparison_tools.py`](code/comparison_tools.py) |
| **LLM Agent Layer** | Request-specific dynamic tool selection, natural-language business rule extraction into typed Pydantic models (`StructuredBusinessRules`), creative interpretation, A/B attribution synthesis, grounded rationale generation | [`code/agent.py`](code/agent.py), [`code/schemas.py`](code/schemas.py) |
| **Independent Evaluator** | Recomputes metrics & allocations from source DBs, audits entity bindings, verifies gross-vs-net math & booking order, checks temporal provenance, scores 7 quality dimensions | [`code/evaluation/main.py`](code/evaluation/main.py) |

Verified `allocations_json` and `decision_metrics_json` are always assembled deterministically from Python tool outputs—the LLM cannot override verified numerical calculations or bypass spending caps.

---

## Dynamic Tool Calling

[`CaseToolSession`](code/agent.py) exposes 12 case-isolated, cutoff-locked tools (`CampaignToolkit` in [`code/tools.py`](code/tools.py) mirrors the reusable standalone interfaces):

1. `get_campaign_brief`, `get_case_scopes`, `query_performance`, `get_ad_limits` (pre-loaded into a deduplicated compact Evidence Packet at Turn 0).
2. `calculate_metrics(rules?)` and `optimize_budget(rules?)` — invoked dynamically when unapplied natural-language constraints (`contribution_terms`, `indivisible_reservations`, `exclusions`, `preferred_scope_ids`) exist. Every numeric and date rule parameter is checked verbatim against `<= as_of` retrieved evidence (`_verify_rules_provenance`).
3. `inspect_creative`, `inspect_video_segment`, `compare_creatives` — multimodal visual inspection via OpenCV + Pillow + vision LLM.
4. `get_peer_ad_evidence` — retrieves competitor/peer creative context strictly for test inspiration (never funded).
5. `analyze_completed_comparison` — aggregates completed experiment arms and attribution metadata.
6. `calculate_test_feasibility` — computes 2+ arm experiment budgets, setup fees, capacity durations, review delays, and deadline fit.

`_select_active_tools` prunes clearly inapplicable tools per request to keep per-turn token footprints low while preserving dynamic model selection.

---

## Budget Optimization

[`code/optimizer.py`](code/optimizer.py) implements objective-specific solvers (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`):

- **Hard Eligibility & Guardrails**: Excludes ineligible scopes (`eligible == 0`), pending/unavailable primary or secondary metrics, failing secondary metrics, `remaining_capacity == 0`, peer ads, and agent-extracted exclusions.
- **Shared Scope & Ad Caps**: Allocates greedily in objective-optimal order (`cost_per_outcome` ascending, `net_value_per_dollar` descending, or expected `outcomes_per_dollar` descending) up to `min(remaining_budget, scope_remaining_cap, ad_limit_cap)`.
- **Indivisible Reservations**: Supports discrete block booking optimization (`indivisible_mode=True`) projecting whole outcomes via `floor(quoted_budget / hist_spend * hist_outcomes)` and signed contribution/incentive schedules.
- **Conservative Unallocated Budget**: Unsupported funds remain in `unallocated_budget_usd` rather than forced into unverified placements.

---

## Multimodal Creative Analysis

[`code/creative_engine.py`](code/creative_engine.py) inspects local visual media without inventing unverified details:

- **Images & Carousels**: Resizes JPG assets via Pillow and packs >3 carousel slides or video keyframes into labeled JPEG contact sheets when targeting 3-image-capped providers.
- **Timestamp-Bounded Video Windows**: Extracts frames strictly inside `[segment_start_ms, segment_end_ms]` with `opencv-python-headless` (`extract_video_frames`), linking `video_segment_metrics` (`cta_clicks_per_100_playbacks`).
- **Shared Visual Asset Cache (`CreativeCache`)**: Caches grounded visual summaries, on-screen text, CTA visibility, and timelines by media SHA-256 hash and exact playback window so shared assets across campaigns are not re-scanned needlessly.
- **No Audio Hallucination**: Sets `audio_analyzed = False` because audio streams are never extracted or transcribed.

---

## A/B Testing & Experiment Feasibility

[`code/comparison_tools.py`](code/comparison_tools.py) handles both historical and forward-looking experimentation:

- **Completed Comparisons (`analyze_completed_comparison`)**: Pools raw spend, outcomes, and secondary numerators/denominators across multi-delivery arms `<= as_of`; preserves `assignment_method`, `changed_element`, and `held_fixed`; and assesses whether arms support isolated single-element attribution vs bundled/confounded variant comparison (`_assess_isolation`).
- **Proposed Follow-Up Tests (`calculate_test_feasibility`)**: Separates proposed experiment budgets (`arms * media_per_arm_usd + one_time_fee_usd`) from rollout allocations (`available_for_test_usd == unallocated_budget_usd`) and verifies delivery duration plus reporting review delay against `result_deadline`.

---

## Validation & Bounded Self-Correction

1. **Deterministic Repairs & Validation** (`_validate_candidate`): Verifies schema validity, budget reconciliation, `arm_id`s, `available_for_test_usd`, valid `evidence_refs` provenance (rejecting temporal leakage), and compliance with signed `ad_limits` conditions (`SignedChecks`).
2. **Pre-Output Factual Audit** (`audit_rationale_facts`, `audit_creative_compliance` shared with `code/evaluation/main.py`): Checks delivery/scope/ad bindings in prose, gross-vs-net calculations, booking rank consistency, truncated sentences, causal overclaims, and unsupported audio/visual statements.
3. **Bounded Retry & Fallback**: Feeds targeted errors back to the LLM for up to `max_correction_attempts = 2` (stripping old invalid drafts to prevent token bloat). If unresolved, `_build_conservative_fallback` emits a schema-valid deterministic plan with no unverified claims.

---

## Provider Failover & Checkpointing

[`code/llm_client.py`](code/llm_client.py) & [`code/main.py`](code/main.py):

- **Provider-Independent Adapter**: Supports Google Gemini (`native` REST + `openai_compat`), Groq, OpenRouter, and OpenAI, with **paid providers blocked by default** (`LLM_ALLOW_PAID_CALLS=false`, `LLM_ALLOW_PAID_FALLBACK=false`).
- **QuotaTracker & RateLimitPacer**: Separates daily TPD/RPD exhaustion (`BillingQuotaExhaustedError`, zero wasted retries) from temporary per-minute RPM/TPM limits (`TransientRateLimitError`, bounded exponential backoff + header-driven pacing) and automatically fails over across configured free models.
- **Atomic Checkpointing & Resume**: `BatchRunner` saves per-case JSON checkpoints and official traces atomically (`tmp.replace`), never fabricates failed rows, and resumes cleanly after quota exhaustion without duplicate runs.

---

## Documented Execution Results

> **Important Distinction:** The 500 competition requests have **no ground-truth reference answers** in the competition files. Therefore, all competition batch metrics below reflect **internal verification** using our independent 7-dimension deterministic evaluator (`code/evaluation/main.py`)—**not official HackerRank competition scores**, which are evaluated externally.

### Competition Batch Run (Internal Verification Only)

- **Run ID:** `scored_run7_assemble` (summed across 19 resumed free-tier invocations)
- **Completion:** **500 / 500** scored requests completed (**0** failed)
- **Internal 7-Dimension Evaluator (`evaluation/evaluation.md`):** **`PASS = 500`, `WARN = 0`, `FAIL = 0`**, **0** header or case-coverage errors
- **Token Usage & API Cost (`evaluation/usage_report.md`):**
  - Total calls: **1,485** (`20` retries)
  - Total tokens: **5,142,586** (`4,516,419` input + `626,167` output; average **10,285.2** tokens/request)
  - Estimated API cost: **$0.0000** (free tiers only: `gemini-3.5-flash-lite` 885 calls / 3,076,676 tokens; `gemini-3.1-flash-lite` 547 calls / 1,915,143 tokens; `openai/gpt-oss-20b` 50 calls / 145,255 tokens; `qwen/qwen3.8-27b` 3 calls / 5,512 tokens)

### Portfolio Synthetic Demo Verification (Offline, Zero API Cost)

Verified directly in this repository against the synthetic `demo_dataset/` (`case_901`–`case_903`, **Apex Brew** & **Northstar Cloud**):

- **Unit & Integration Tests (`python -m unittest code.tests.test_demo -v`):** **4 / 4 passed** (temporal cutoffs & snapshot revisions, objective optimization & exact threshold boundaries, OpenCV video frame extraction & paid-provider/failover guards, end-to-end mocked batch + 7-dimension evaluator including negative factual-error detection).
- **Demo Pipeline (`python scripts/run_demo.py`):** **3 / 3** synthetic cases completed (`0` failed), **0** schema errors, and **`PASS = 3`** from the independent evaluator.

---

## Technology Stack

- **Language:** Python 3.12+
- **LLM & Provider SDKs:** `openai`, `httpx`, `python-dotenv` (Gemini native/OpenAI-compat, Groq, OpenRouter/OpenAI optional)
- **Validation & Schemas:** `pydantic` v2 (`extra="forbid"`)
- **Multimodal Media Processing:** `opencv-python-headless`, `pillow`, `numpy`
- **Data & Persistence:** `sqlite3`, `csv`, `pandas`, `decimal`

---

## Installation & Usage

### 1. Setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env   # Optional for live free-tier runs; leave blank for offline demo
```

### 2. Run Offline Verification & Synthetic Demo (No API Key Required)

```bash
# Run full synthetic demonstration test suite
python -m unittest code.tests.test_demo -v

# Run all discovered tests (competition dataset tests skip cleanly when dataset/ is absent)
python -m unittest discover -s code/tests -v

# Execute the end-to-end offline demo pipeline on demo_dataset/ -> demo_output/
python scripts/run_demo.py
```

### 3. Run with Live Free-Tier API Keys (`GEMINI_API_KEY` / `GROQ_API_KEY` in `.env`)

```bash
# Verify provider authentication, tool calling, JSON mode, and vision
python -m code.llm_client --preflight

# Run the agent on demo_dataset/ using live configured free-tier models
python -m code.main --dataset-dir demo_dataset --mode scored --workers 1 --output demo_output/live_output.csv --trace-dir demo_output/live_traces --usage-report demo_output/live_usage.md

# Run the independent 7-dimension evaluator
python -m code.evaluation.main --csv demo_output/live_output.csv --dataset-dir demo_dataset --mode scored --trace-dir demo_output/live_traces --report-out demo_output/live_evaluation.md
```

---

## Project Limitations

- **Official Competition Ground Truth Unavailable:** Official HackerRank evaluation scores are external; internal `500/500 PASS` results reflect deterministic constraint, provenance, and consistency audits rather than hidden reference labels.
- **No Audio Analysis:** Video inspection relies purely on sampled OpenCV visual frames (`audio_analyzed = False`) and cannot verify spoken voiceovers or soundtrack cues.
- **Shared Validation Helper:** As documented in [`code/agent.py`](code/agent.py), the agent's pre-output validator reuses `audit_rationale_facts` and `audit_creative_compliance` from [`code/evaluation/main.py`](code/evaluation/main.py) as self-correction checks; independent metric/optimizer recomputation, constraint checks, and leakage audits run in the evaluator.
- **LLM & Quota Nondeterminism:** Free-tier quota failovers across models and minor phrasing differences at runtime can vary extracted rules and rationale wording across live runs, while deterministic optimization remains reproducible given fixed extracted rules.
- **Portfolio Demo Dataset Scope:** `demo_dataset/` is a compact, synthetic 3-case dataset built specifically to demonstrate all pipeline paths safely without distributing competition assets; full 48-test suite regression (`test_foundation.py`, `test_phase3.py`, `test_phase31.py`) requires the original `dataset/` directory.

