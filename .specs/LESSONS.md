# LESSONS — auto-maintained by scripts/lessons.py

> Machine-owned. Do NOT hand-edit. Changes are overwritten on the next `lessons.py` write.
> Canonical state lives in `.specs/lessons.json`. Edit lessons only via the script.
> promote_threshold=2 distinct features · window_days=45 · quarantine_threshold=2

## Confirmed (load these at Specify/Design)

Corroborated across multiple features. Safe to apply as guidance.

### L-001 — When the spec gives a worked example (a size, a limit), drive the real adapter call site with an input that triggers it; testing only the pure helper leaves the wiring unpinned.
- signal: `surviving_mutant` · recurrence: 3 feature(s) · scope: `adapters` · harmful: 0
- features: m1-capture, m2-person-detection, m4-face
- evidence: Q14 window.py:81 (adapters) (+2 more)
- last seen: 2026-12-06T00:41:58Z

### L-002 — Extract option-to-behaviour decisions in the CLI composition root into pure, injectable functions and test them, plus one end-to-end wiring test.
- signal: `surviving_mutant` · recurrence: 2 feature(s) · scope: `cli` · harmful: 0
- features: m1-capture, m2-person-detection
- evidence: M1 validation P01-P06 (cli) (+1 more)
- last seen: 2026-12-06T00:07:58Z

### L-009 — Test a threshold at its exact boundary value, not only just below it.
- signal: `surviving_mutant` · recurrence: 2 feature(s) · scope: `domain` · harmful: 0
- features: m2-person-detection, m4-face
- evidence: M07 tracking/domain/postprocess.py:34 (DET-03) (domain) (+1 more)
- last seen: 2026-12-06T00:41:59Z

## Candidates (under observation — do NOT load as guidance yet)

Seen once or not yet corroborated. Tracked, not trusted.

### L-003 — Assert which item carries a flag or value (identity), not only how many do.
- signal: `surviving_mutant` · recurrence: 1 feature(s) · scope: `tests` · harmful: 0
- features: m1-capture
- evidence: Q09 probe.py:60 (tests)
- last seen: 2026-12-05T22:20:45Z

### L-004 — Prove something is absent by comparing with the expected background, not by the absence of a marker colour (a blackout would also pass).
- signal: `spec_precision_gap` · recurrence: 1 feature(s) · scope: `tests` · harmful: 0
- features: m1-capture
- evidence: Q13 test_multi_monitor.py:85 (tests)
- last seen: 2026-12-05T22:20:45Z

### L-005 — Timing behaviour is tested with an injected clock, never wall time or sleeps; assertions read shared state thread-safely.
- signal: `surviving_mutant` · recurrence: 1 feature(s) · scope: `tests` · harmful: 0
- features: m1-capture
- evidence: M1 validation timing rows (tests)
- last seen: 2026-12-05T22:20:45Z

### L-006 — When an AC lists several facts an error message must carry, assert each of them, not only the shared suffix.
- signal: `ac_gap` · recurrence: 1 feature(s) · scope: `adapters` · harmful: 0
- features: m2-person-detection
- evidence: DET-06 tracking/adapters/yolox.py:49 (adapters)
- last seen: 2026-12-06T00:07:58Z

### L-007 — Fast tests must not depend on files in the working directory such as pulled models; point them at a tmp directory so the kill holds on a clean clone.
- signal: `surviving_mutant` · recurrence: 1 feature(s) · scope: `tests` · harmful: 0
- features: m2-person-detection
- evidence: M14 cli/run.py:107; test_cli_run.py:51 depends on ./models (tests)
- last seen: 2026-12-06T00:07:59Z

### L-008 — When the spec requires a side effect such as a logged warning, assert it at the call site with caplog; testing only the pure text builder leaves the emission unpinned.
- signal: `surviving_mutant` · recurrence: 1 feature(s) · scope: `adapters` · harmful: 0
- features: m2-person-detection
- evidence: M11 shared/adapters/onnx_runtime.py:99 (GPU-03) (adapters)
- last seen: 2026-12-06T00:07:59Z

### L-010 — Pin every vendor setting the spec names (thresholds, options) by reading it back from the built object or a pure options builder; end-to-end behaviour on one sample rarely discriminates it.
- signal: `surviving_mutant` · recurrence: 1 feature(s) · scope: `adapters` · harmful: 0
- features: m4-face
- evidence: M12 yunet.py:26, M20 mediapipe_fitter.py:18 (FDT-01, LMK-01) (adapters)
- last seen: 2026-12-06T00:41:59Z

### L-011 — Choose a test input on which the correct and the plausible wrong implementation give different results, and assert that difference once as a guard.
- signal: `surviving_mutant` · recurrence: 1 feature(s) · scope: `tests` · harmful: 0
- features: m4-face
- evidence: M10 yunet.py:90 vs test_yunet.py:133-139 (iteration 2) (tests)
- last seen: 2026-12-06T00:42:00Z

### L-012 — Keep each spec-named setting in one place on the production path; a second copy of a default in a wrapper is unpinned by tests of the first.
- signal: `surviving_mutant` · recurrence: 1 feature(s) · scope: `adapters` · harmful: 0
- features: m4-face
- evidence: N01 yunet.py:76-85 (iteration 2) (adapters)
- last seen: 2026-12-06T00:42:01Z

### L-013 — When a validator accepts a config value, specify and test the behaviour at the smallest accepted value, so no valid config yields a component that cannot work.
- signal: `spec_precision_gap` · recurrence: 1 feature(s) · scope: `domain` · harmful: 0
- features: m3-tracking
- evidence: SPG-1 tracking/domain/bytetrack.py:98 (lost_seconds below one frame period drops tracked people) (domain)
- last seen: 2026-12-06T01:56:24Z

### L-014 — When the spec requires a resource to be closed, assert the close itself with a recording double; an outcome another mechanism already guarantees, such as flushed file content, does not pin it.
- signal: `surviving_mutant` · recurrence: 1 feature(s) · scope: `cli` · harmful: 0
- features: m6-expression
- evidence: M20 src/vultus/cli/run.py:235 (EVT-04 close-on-exit) (cli)
- last seen: 2026-12-06T03:03:07Z

### L-015 — When two data sources have equal sizes, a length assertion cannot tell them apart: make each source's samples distinguishable and assert which samples went in.
- signal: `surviving_mutant` · recurrence: 1 feature(s) · scope: `tests` · harmful: 0
- features: r4-collect-finetune
- evidence: M19 cli/own_data.py (tests)
- last seen: 2026-12-06T05:59:30Z

### L-016 — Every except branch with a side effect (cleanup, discard) needs its own test raising that exception type, not only the most common one.
- signal: `surviving_mutant` · recurrence: 1 feature(s) · scope: `cli` · harmful: 0
- features: r4-collect-finetune
- evidence: M20 cli/collect.py (cli)
- last seen: 2026-12-06T05:59:30Z

### L-017 — A parameterised formula needs one hand-computed value at a non-trivial parameter on an uneven input; identity and uniform-input cases cannot see the parameter.
- signal: `surviving_mutant` · recurrence: 1 feature(s) · scope: `domain` · harmful: 0
- features: r4-collect-finetune
- evidence: M08 learning/domain/calibration.py (domain)
- last seen: 2026-12-06T05:59:31Z

### L-018 — When a command applies per-item settings, the test must give the items different settings and data on which those settings change the outcome.
- signal: `surviving_mutant` · recurrence: 1 feature(s) · scope: `tests` · harmful: 0
- features: r4-collect-finetune
- evidence: M23 cli/compare.py (tests)
- last seen: 2026-12-06T05:59:31Z

### L-019 — A spec that says round must state how halves round, and the tests need a case with a fractional part of .5 or more.
- signal: `spec_precision_gap` · recurrence: 1 feature(s) · scope: `spec` · harmful: 0
- features: r4-collect-finetune
- evidence: FTN-01 repeat_factor (spec)
- last seen: 2026-12-06T05:59:31Z

## Quarantined (failed when applied — ignore)

A confirmed lesson that recurred alongside failure. Kept for the maintainer to review.

_none_
