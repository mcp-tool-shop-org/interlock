# interlock: how it works

Mapped at 2026-12-29 from commit 90ca471 by Atlas 1.28.0.

## What this is

interlock routes each job to a model, engine and device from a receipt-backed table. (written by a person)

10 parts, mostly Python (129 files), CSS (2), TypeScript (2), Astro (1), JavaScript (1) and shell (1). Work enters through 5 doors; the busiest is CI, which reaches 3 parts. It publishes to PyPI. It deploys a site to GitHub Pages. People run interlock.

## What changed since 2026-12-05 (a10fb43)

- CI's push trigger now also names `site/astro.config.mjs`, `site/package-lock.json` and `site/package.json`.
- Release now also starts when a tag matching `v*` is pushed.
- Release no longer starts when a release is published.
- experiments/c2-generate/spec.yaml is now also read by tests/test_validation_pipeline.py.
- experiments/e2/spec.yaml is now also read by tests/test_table_compaction.py.
- site/astro.config.mjs is now read by tests/test_site_a11y_and_workflows.py.
- And 2 more new writers and readers of places.
- 4 files added and 29 changed content, across 5 parts.

## What comes in

1. **CI.** On a pull request to main; on a push to main touching 14 paths; or by hand. Runs src/interlock/cli.py, tests/fuzz_receipts.py, tests/test_desktop_names.py and 68 more.
2. **Release.** When a tag matching `v*` is pushed; or by hand. Checks src/interlock/.
3. **Deploy site to GitHub Pages.** On a push to main touching 2 paths; or by hand. Runs site/astro.config.mjs and site/src/.
4. **OpenSSF Scorecard.** On a `branch_protection_rule` event; on a schedule (`43 15 * * 1`), Monday at 15:43 UTC; or by hand. Runs no file this map can see.
5. **interlock** (a command people run). Runs src/interlock/cli.py.

## What happens through CI

1. The workflow runs src/interlock/cli.py in src and tests/fuzz_receipts.py, tests/test_desktop_names.py and tests/ in tests.
2. That reaches scripts (2 files).
3. It uploads coverage to Codecov.

## Who reads the results

CI writes nothing this map can see.

## The other doors

**Release** checks src/interlock/, publishes to PyPI, creates a GitHub release, and uploads dist/* to the release.

**Deploy site to GitHub Pages** runs site/astro.config.mjs and site/src/, and deploys the site.

**OpenSSF Scorecard** runs no file this map can see and uploads a SARIF report to code scanning.

**interlock** (a command people run) runs src/interlock/cli.py.

## What breaks what

- **src** is imported by 1 part (scripts), and by 1 more only from tests; it sits on the path of 3 doors.
- **scripts** is imported only from tests, by 1 part (tests), and sits on the path of 1 door.

## What tends to change together

- **site/src/site-config.ts** and **src/interlock/__init__.py** changed together in 15 of 19 commits.
- **src/switchyard/adapters/openvino.py** and **tests/test_openvino_adapter.py** changed together in 17 of 24 commits.
- **src/interlock/harness/fill.py** and **tests/test_e5_preflight.py** changed together in 5 of 9 commits, and the tests part imports the src part.
- **tests/fake_ollama.py** and **tests/test_packaging.py** changed together in 5 of 9 commits, inside the tests part.
- **src/switchyard/harness/receipts.py** and **src/switchyard/receipt.py** changed together in 7 of 13 commits.

1 file changed together with its own test, as expected.

Confidence is low: fewer than 25 source files reach 10 revisions in the window.

Window: 180 days; a pair counts from 3 shared commits, since 16 source files reach 10 revisions; the floor rises to 10 when 25 do.

## What no test touches

Every code part is imported by at least one test.

verify.sh runs in no workflow.

## Written but never read

No place this map can see is written, so none goes unread.

## Helpers that look duplicated

No two parts export a helper that looks alike.

## Generated, never hand-edited

Nothing in this repository writes to a tracked place this map can see.

## Hand-authored

People write .github/, docs/ and the repository root. The data in assets/, experiments/, receipts/ and table/ is written by no code this map names; 5 writes with paths built at run time may land here.

## Where to start

.github/workflows/ci.yml → src/interlock/cli.py → src/interlock/receipt.py → src/interlock/devices.py

Read those in order to follow one pull request end to end.

Beside the path, src/interlock/receipt.py also calls src/interlock/families.py.

## What this map cannot see

- 1 import site names a declared dependency that shares its name with a local module (openvino); it is read as the dependency, which is not in this repository.
- 5 writes and 6 reads use paths built at run time and are not named here.
- 17 writes and 51 reads go to a path their caller passes, not to this repository.
- 9 reads go to the directory the command is run in (experiments/, interlock.toml, logs/ and 4 more places), not to this repository.
- 18 files belong to no part: site/astro.config.mjs, site/package-lock.json, site/package.json and 15 more.
- Statistics confidence is low: fewer than 25 source files reach 10 revisions in the window.

Regenerate with `npx --yes @dogfood-lab/atlas map`.
