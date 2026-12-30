#!/usr/bin/env bash
# Install, lint, typecheck, audit, test, build, and smoke-check. A live device is not started.
set -euo pipefail
cd "$(dirname "$0")"
uv sync --frozen --extra relay
uv run ruff check
uv run mypy src/interlock
uv run --with pip-audit==2.10.1 pip-audit
uv run pytest
uv build
npx --yes @dogfood-lab/atlas@1.28.0 check
uv run interlock check
uv run python -c "
import sys
from tests.test_desktop_names import MIN_CHECKED_FILES, scan_tree
hits, read_count = scan_tree()
if hits:
    print('\n'.join(hits), file=sys.stderr)
    sys.exit(1)
if read_count < MIN_CHECKED_FILES:
    print(f'checked only {read_count} files (floor is {MIN_CHECKED_FILES})', file=sys.stderr)
    sys.exit(1)
"
uv run interlock --help >/dev/null
