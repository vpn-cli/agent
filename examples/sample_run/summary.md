## Task

mean() crashes on an empty list. Make it raise a ValueError with a clear message instead, and add tests.

## Result

**VERIFIED**: 1 test was already failing before the change (tests/test_stats.py::test_median_even); no new failures.

Tests: 1 failed, 9 passed in 0.20s (exit 1) -> 1 failed, 10 passed in 0.20s (exit 1)

## Plan

**Summary:** Make mean() raise ValueError with a clear message on an empty list and add unit tests.

**Steps:**
1. Update mean() in mathutils/stats.py to check for empty values and raise ValueError("values must not be empty").
2. Add test_mean_empty() in tests/test_stats.py to verify ValueError is raised on an empty list.

**Assumptions:**
- mean() should raise ValueError with a clear message when given an empty list (matching median()'s pattern: raise ValueError("values must not be empty")).

## Files changed

| Path | +Lines | -Lines | Change |
| --- | ---: | ---: | --- |
| `mathutils/stats.py` | +2 | -0 | modified |
| `tests/test_stats.py` | +6 | -0 | modified |

## What changed and why

*(agent's explanation; the status above comes from the harness)*

Updated mean() in mathutils/stats.py to raise ValueError("values must not be empty") when passed an empty list, and added test_mean_empty() test in tests/test_stats.py verifying the new behavior.

## Commands run

| # | Origin | Command | Exit Code | Result |
| ---: | --- | --- | --- | --- |
| 1 | harness | `python -m pytest -q -rA` | 1 | 1 failed, 9 passed in 0.20s |
| 2 | agent | `python -m pytest -q tests/test_stats.py` | 1 | 1 failed, 3 passed in 0.19s |
| 3 | agent | `python -m pytest -q tests/test_stats.py -k test_mean` | 0 | 2 passed, 2 deselected in 0.02s |
| 4 | harness | `python -m pytest -q -rA` | 1 | 1 failed, 10 passed in 0.20s |

## Test comparison

- Verdict: `no_new_failures` — 1 test was already failing before the change (tests/test_stats.py::test_median_even); no new failures.
- Introduced: (none)
- Fixed: (none)
- Still failing: `tests/test_stats.py::test_median_even`
- Missing: (none)

## Repair rounds used

0 of 3

## Unresolved issues, assumptions and limitations

- Pre-existing failure still failing: tests/test_stats.py::test_median_even
- Plan assumption: mean() should raise ValueError with a clear message when given an empty list (matching median()'s pattern: raise ValueError("values must not be empty")).

## Artifacts

- Patch: `D:\Projects\agent\runs\20261210-160900\changes.patch`
- Log: `D:\Projects\agent\runs\20261210-160900\log.jsonl`
- Summary: `D:\Projects\agent\runs\20261210-160900\summary.md`
