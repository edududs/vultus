# LESSONS — auto-maintained by scripts/lessons.py

> Machine-owned. Do NOT hand-edit. Changes are overwritten on the next `lessons.py` write.
> Canonical state lives in `.specs/lessons.json`. Edit lessons only via the script.
> promote_threshold=2 distinct features · window_days=45 · quarantine_threshold=2

## Confirmed (load these at Specify/Design)

Corroborated across multiple features. Safe to apply as guidance.

### L-001 — When the spec gives a worked example (a size, a limit), drive the real adapter call site with an input that triggers it; testing only the pure helper leaves the wiring unpinned.
- signal: `surviving_mutant` · recurrence: 2 feature(s) · scope: `adapters` · harmful: 0
- features: m1-capture, m4-face
- evidence: Q14 window.py:81 (adapters) (+1 more)
- last seen: 2026-12-06T00:01:02Z

## Candidates (under observation — do NOT load as guidance yet)

Seen once or not yet corroborated. Tracked, not trusted.

### L-002 — Extract option-to-behaviour decisions in the CLI composition root into pure, injectable functions and test them, plus one end-to-end wiring test.
- signal: `surviving_mutant` · recurrence: 1 feature(s) · scope: `cli` · harmful: 0
- features: m1-capture
- evidence: M1 validation P01-P06 (cli)
- last seen: 2026-12-05T22:20:44Z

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

### L-006 — Pin every vendor setting the spec names (thresholds, options) by reading it back from the built object or a pure options builder; end-to-end behaviour on one sample rarely discriminates it.
- signal: `surviving_mutant` · recurrence: 1 feature(s) · scope: `adapters` · harmful: 0
- features: m4-face
- evidence: M12 yunet.py:26, M20 mediapipe_fitter.py:18 (FDT-01, LMK-01) (adapters)
- last seen: 2026-12-06T00:01:02Z

### L-007 — Pair every property test over a numeric threshold with worked examples at the exact boundary and one past it; random draws rarely hit the boundary.
- signal: `surviving_mutant` · recurrence: 1 feature(s) · scope: `tests` · harmful: 0
- features: m4-face
- evidence: M18 geometry.py:67 (LMK-05) (tests)
- last seen: 2026-12-06T00:01:03Z

### L-008 — Choose a test input on which the correct and the plausible wrong implementation give different results, and assert that difference once as a guard.
- signal: `surviving_mutant` · recurrence: 1 feature(s) · scope: `tests` · harmful: 0
- features: m4-face
- evidence: M10 yunet.py:90 vs test_yunet.py:133-139 (iteration 2) (tests)
- last seen: 2026-12-06T00:06:07Z

### L-009 — Keep each spec-named setting in one place on the production path; a second copy of a default in a wrapper is unpinned by tests of the first.
- signal: `surviving_mutant` · recurrence: 1 feature(s) · scope: `adapters` · harmful: 0
- features: m4-face
- evidence: N01 yunet.py:76-85 (iteration 2) (adapters)
- last seen: 2026-12-06T00:06:07Z

## Quarantined (failed when applied — ignore)

A confirmed lesson that recurred alongside failure. Kept for the maintainer to review.

_none_
