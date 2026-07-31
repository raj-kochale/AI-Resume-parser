# TASKS

Progress tracker for the AI recruitment platform.
Markers: `[ ]` Not Started · `[-]` In Progress · `[x]` Completed

Rule: one subtask at a time. After each, run → verify → debug → re-run → mark →
ask before continuing. Never continue automatically.

---

## Milestone 1 — Layered refactor
- [x] Fix dependency (`docx` → `python-docx`)
- [x] Extract domain models (`domain/models.py`)
- [x] Extract document readers (`adapters/readers/`)
- [x] Typed config (`config.py`)
- [x] LLM provider port + Groq adapter
- [x] Services: jd_parser, resume_parser, matcher
- [x] Pipeline + CLI, loop bugs fixed
- [x] pytest suite + end-to-end run

## Milestone 2 — Token efficiency
- [x] Compact schema hints (`prompts/schema_hint.py`)
- [x] Compact JSON payloads (`exclude_defaults`)
- [x] `max_output_tokens` cost cap

## Milestone 3 — Semantic skill matching
- [x] EmbeddingProvider port + pure similarity math
- [x] `rule_score` accepts optional semantic matches (monotonic, safe default)
- [x] Gemini embedding adapter + cache
- [x] Semantic rescue service (z-score vs null baseline)
- [x] Wired behind `--semantic`, calibration script, live-verified

## Milestone 4 — Resume parsing / OCR
- [x] PDF / DOCX readers (pre-existing, verified)
- [x] OCR fallback for scanned PDFs (`adapters/ocr/`, `--ocr`)
- [x] Full chain verified: scan → OCR → parse → Pydantic

## Milestone 5 — Job description parser
- [x] All six fields extracted + Pydantic-validated
- [x] Labelled 8-JD corpus (`data/jds/`)
- [x] Accuracy eval harness (`scripts/eval_jd_parser.py`, `evals/`)
- [x] Debug to stable — 97.5% mean, gate PASS
- [x] Fallback providers (Gemini, OpenRouter) so quota can't block measurement

## Milestone 6 — Candidate matching  ← CURRENT
- [x] Normalize skills (`domain/scoring.normalize_skill`)
- [x] Compare experience (deterministic ratio)
- [x] Compare education (`domain/education.py`, level-aware) — NEW
- [x] Deterministic weighted score (weights sum to 1.0, asserted)
- [x] Generate embeddings + compute similarity (feeds deterministic path)
- [x] AI used ONLY to explain (`MatchExplanation`, no score field)
- [x] Tests (202 pass) + live deterministic verification (`--no-explain`)
- [x] Edge cases: unknown/empty education, "B.E."/"M.S." spaced forms,
      "systems"≠MS false-positive guard, explanation-failure fallback

> Live end-to-end *with* explanation is quota-blocked (Groq 429, daily token
> limit). Scoring itself needs no LLM and is verified live + by tests.

## Milestone 7 — Persistence & API (from architecture)  — future
- [ ] Postgres + SQLAlchemy + Alembic, `org_id` from migration #1
- [ ] FastAPI endpoints (async `202` + poll contract)
- [ ] Object storage for uploads
- [ ] Result caching (versioned keys)

## Milestone 8 — Multi-tenant SaaS  — future
- [ ] Auth (SSO/SCIM), RBAC, row-level tenant isolation
- [ ] Usage metering + rate limits
- [ ] Audit log (append-only)
