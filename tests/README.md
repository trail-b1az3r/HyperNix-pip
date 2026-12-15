# Tests

One folder per part of HyperNix, named like the package it tests, so the
tests for `src/hypernix/t1api/` are in `tests/t1api/`, and so on:

| Folder | Covers |
| --- | --- |
| `audio/`, `chat/`, `data/`, `dilute/`, `elements/`, `evaluation/`, `hyperlink/`, `interfaces/`, `models/`, `monitoring/`, `neuron/`, `optimizers/`, `quant/`, `runtime/`, `scriptgen/`, `security/`, `system/`, `t1api/`, `t1sdk/`, `timing/`, `training/`, `waiter/` | `src/hypernix/<same name>/` |
| `ios/` | the HyperLink iPhone and iPad app in `ios/` |
| `desktop/` | the desktop studio in `desktop/` |
| `docs/` | the changelog, the wiki and the documentation site |
| `repo/` | CI, the release workflow, the installers, and checks that span the whole repository |

A test that covers several packages lives with the one it mostly
exercises. `conftest.py` and the shared helpers (`sdk_bridge.py`,
`shell_support.py`) stay at the top, and every folder is on the import
path, so a test can import a helper from a test in another folder.

Run everything with `pytest`, one area with `pytest tests/t1api`, or one
file with `pytest tests/t1api/test_mcp.py`.

## By release series

CI runs the suite as seven jobs per platform and Python, one for each
release series that added the tests: `older` (before 0.50), `0.5x`,
`0.6x`, `0.70`, `0.71`, `0.72` and `0.73`. Run one locally with
`pytest --series 0.72`. `release_series.json` says which series each file
belongs to; a new test file that it does not list runs with the newest
series, so add it there when the next series starts.

A quick run of only lint and the Python tests on Windows and macOS (3.12
and 3.15) is `ci.yml`'s *Run workflow* with **quick** ticked.
