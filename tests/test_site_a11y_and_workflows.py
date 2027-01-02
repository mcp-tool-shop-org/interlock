"""Regression checks for site accessibility tokens, Dependabot grouping, and workflow hardening."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
SITE = ROOT / "site"
SITE_DIST = SITE / "dist"


def _load_workflow(name: str) -> tuple[str, dict]:
    text = (WORKFLOWS / name).read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    assert isinstance(data, dict), f"{name} did not parse to a mapping"
    return text, data


def test_starlight_custom_css_scopes_light_and_dark_amber_tokens():
    css = (SITE / "src" / "styles" / "starlight-custom.css").read_text(encoding="utf-8")
    assert not css.lstrip().startswith(":root {")
    assert "\n:root {" not in css
    assert ":root:not([data-theme='light'])" in css
    assert ":root[data-theme='light']" in css
    for token in ("#451a03", "#d97706", "#fbbf24", "#fef3c7", "#92400e", "#78350f"):
        assert token in css, f"missing expected amber token {token}"
    assert "#b45309" not in css.lower()


def test_site_config_package_and_mobile_menu_escape_handler():
    pkg = json.loads((SITE / "package.json").read_text(encoding="utf-8"))
    assert pkg["dependencies"]["@mcptoolshop/site-theme"] == "^2.4.2"
    assert pkg["scripts"]["check"] == "astro check"
    dev_deps = pkg["devDependencies"]
    assert "@astrojs/check" in dev_deps
    assert "typescript" in dev_deps
    overrides = pkg["overrides"]
    assert overrides["css-what"] == "^8.1.0"
    assert overrides["domutils"] == "^4.1.0"
    assert overrides["postcss-selector-parser"] == "^7.2.1"

    astro_cfg = (SITE / "astro.config.mjs").read_text(encoding="utf-8")
    assert "alt: ''" in astro_cfg
    assert "Search: './src/components/Search.astro'" in astro_cfg
    assert "MarkdownContent: './src/components/MarkdownContent.astro'" in astro_cfg

    search_astro = (SITE / "src" / "components" / "Search.astro").read_text(encoding="utf-8")
    assert "site-search button[data-open-modal]" in search_astro
    assert "shortcut.remove()" in search_astro
    md_astro = (SITE / "src" / "components" / "MarkdownContent.astro").read_text(encoding="utf-8")
    assert "wrapAccessibleTablesHtml" in md_astro
    env_dts = (SITE / "src" / "env.d.ts").read_text(encoding="utf-8")
    assert "@mcptoolshop/site-theme/accessible-tables" in env_dts

    index_astro = (SITE / "src" / "pages" / "index.astro").read_text(encoding="utf-8")
    assert "header details" in index_astro
    assert "'Escape'" in index_astro
    assert "summary?.focus()" in index_astro
    assert 'a[href^="#"]' in index_astro


def test_dependabot_groups_site_security_updates_without_majors():
    config = yaml.safe_load((ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8"))
    ecosystems = {entry["package-ecosystem"]: entry for entry in config["updates"]}
    assert set(ecosystems) == {"uv", "npm", "github-actions"}
    site_entry = ecosystems["npm"]
    assert site_entry["directory"] == "/site"
    sec_group = site_entry["groups"]["site-security"]
    assert sec_group["applies-to"] == "security-updates"
    assert sec_group["patterns"] == ["*"]
    assert sec_group["update-types"] == ["minor", "patch"]


def test_every_checkout_step_disables_persisted_credentials():
    checked = 0
    for workflow_path in sorted(WORKFLOWS.glob("*.yml")):
        data = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
        for job_name, job in data["jobs"].items():
            for step in job.get("steps", []):
                uses = step.get("uses", "")
                if uses.startswith("actions/checkout@"):
                    checked += 1
                    assert step.get("with", {}).get("persist-credentials") is False, (
                        f"{workflow_path.name}:{job_name} checkout missing persist-credentials: false"
                    )
    assert checked >= 6


def test_ci_workflow_isolates_codecov_and_audits_site():
    text, data = _load_workflow("ci.yml")
    push_paths = data[True]["push"]["paths"]
    assert "site/**" in push_paths

    jobs = data["jobs"]
    assert list(jobs.keys()) == ["test", "test-py313", "test-py314", "codecov", "site-changes", "site-check"]

    test_job = jobs["test"]
    assert test_job["permissions"] == {"contents": "read"}
    test_steps = test_job["steps"]
    assert any("uv run mypy src/interlock" in s.get("run", "") for s in test_steps)
    assert any(
        "uv export --frozen --all-extras" in s.get("run", "") and "pip-audit" in s.get("run", "")
        for s in test_steps
    )
    for py_leg in ("test-py313", "test-py314"):
        assert any("uv run mypy src/interlock" in s.get("run", "") for s in jobs[py_leg]["steps"])

    upload_steps = [s for s in test_steps if s.get("uses", "").startswith("actions/upload-artifact@")]
    assert len(upload_steps) == 1
    assert upload_steps[0]["with"]["name"] == "codecov-coverage"
    assert upload_steps[0]["with"]["path"] == "coverage.xml"
    assert upload_steps[0]["with"]["if-no-files-found"] == "error"
    assert upload_steps[0]["with"]["retention-days"] == 3
    assert upload_steps[0]["with"]["overwrite"] is True
    assert not any(s.get("uses", "").startswith("codecov/codecov-action@") for s in test_steps)

    codecov_job = jobs["codecov"]
    assert codecov_job["needs"] == "test"
    assert codecov_job["permissions"] == {"contents": "read", "id-token": "write"}
    assert any(s.get("uses", "").startswith("actions/download-artifact@") for s in codecov_job["steps"])
    assert any(s.get("uses", "").startswith("codecov/codecov-action@") for s in codecov_job["steps"])
    assert text.index("\n  test-py314:\n") < text.index("\n  codecov:\n")

    site_changes_runs = [s.get("run", "") for s in jobs["site-changes"]["steps"]]
    assert any(".github/workflows/pages.yml" in r for r in site_changes_runs)
    assert any("${BASE}...${HEAD_SHA}" in r for r in site_changes_runs)

    site_check = jobs["site-check"]
    assert site_check["needs"] == "site-changes"
    assert site_check["permissions"] == {"contents": "read"}
    assert site_check["timeout-minutes"] == 15
    node_step = next(s for s in site_check["steps"] if s.get("uses", "").startswith("actions/setup-node@"))
    assert node_step["with"]["node-version"] == 22
    assert node_step["with"]["cache"] == "npm"
    assert node_step["with"]["cache-dependency-path"] == "site/package-lock.json"
    site_runs = [s.get("run", "") for s in site_check["steps"]]
    assert any("npm ci" in r for r in site_runs)
    assert any("npm audit --audit-level=moderate" in r for r in site_runs)
    assert any("npm run check" in r for r in site_runs)
    assert any("npm run build" in r for r in site_runs)


def test_pages_scorecard_and_release_workflow_hardening():
    _, pages = _load_workflow("pages.yml")
    assert pages["permissions"] == {}
    assert pages["concurrency"]["cancel-in-progress"] is False
    assert pages["jobs"]["build"]["permissions"] == {"contents": "read"}
    assert pages["jobs"]["build"]["timeout-minutes"] == 10
    assert pages["jobs"]["deploy"]["permissions"] == {"pages": "write", "id-token": "write"}
    assert pages["jobs"]["deploy"]["timeout-minutes"] == 10
    pages_node = next(
        s for s in pages["jobs"]["build"]["steps"] if s.get("uses", "").startswith("actions/setup-node@")
    )
    assert pages_node["with"]["cache"] == "npm"
    assert pages_node["with"]["cache-dependency-path"] == "site/package-lock.json"
    pages_runs = [s.get("run", "") for s in pages["jobs"]["build"]["steps"]]
    audit_idx = next(i for i, r in enumerate(pages_runs) if "npm audit --audit-level=moderate" in r)
    check_idx = next(i for i, r in enumerate(pages_runs) if "npm run check" in r)
    build_idx = next(i for i, r in enumerate(pages_runs) if "npm run build" in r)
    assert audit_idx < check_idx < build_idx

    _, scorecard = _load_workflow("scorecard.yml")
    assert scorecard["permissions"] == {}
    assert scorecard["jobs"]["analysis"]["permissions"] == {
        "contents": "read",
        "actions": "read",
        "security-events": "write",
        "id-token": "write",
    }

    release_text, release = _load_workflow("release.yml")
    assert "TAG_PINNED" in release_text
    assert release[True]["workflow_dispatch"]["inputs"]["dry_run"]["type"] == "boolean"
    verify_job = release["jobs"]["verify"]
    assert verify_job["permissions"] == {"contents": "read"}
    assert verify_job["timeout-minutes"] == 25
    verify_runs = [s.get("run", "") for s in verify_job["steps"]]
    for expected in (
        "uv sync --frozen --extra relay",
        "uv run ruff check",
        "uv run mypy src/interlock",
        "pip-audit",
        "uv run pytest",
        "uv run interlock check",
    ):
        assert any(expected in r for r in verify_runs), f"release verify missing {expected}"
    assert release["jobs"]["build"]["needs"] == "verify"
    assert "dry_run" in release["jobs"]["build"]["if"]
    assert release["jobs"]["publish"]["environment"] == "pypi"
    release_steps = release["jobs"]["release"]["steps"]
    create_step = next(s for s in release_steps if s.get("name") == "Create and seal immutable GitHub Release")
    assert create_step["env"]["TAG"] == "${{ github.ref_name }}"
    assert "${{ github.ref_name }}" not in create_step["run"]
    assert "^v[0-9]+\\.[0-9]+\\.[0-9]+([.-][0-9A-Za-z.-]+)?$" in create_step["run"]


def test_every_step_based_workflow_job_has_explicit_timeout():
    checked = 0
    for workflow_path in sorted(WORKFLOWS.glob("*.yml")):
        data = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
        for job_name, job in data["jobs"].items():
            if "steps" in job:
                checked += 1
                assert isinstance(job.get("timeout-minutes"), int) and job["timeout-minutes"] > 0, (
                    f"{workflow_path.name}:{job_name} missing explicit timeout-minutes"
                )
    assert checked >= 12


@pytest.mark.skipif(not SITE_DIST.is_dir(), reason="site/dist not built in this environment")
def test_built_site_accessibility_and_escaping():
    index_html = (SITE_DIST / "index.html").read_text(encoding="utf-8")
    assert "&amp;lt;" not in index_html
    assert "&amp;gt;" not in index_html
    assert "overflow-x-auto" in index_html
    assert 'tabindex="0"' in index_html
    assert 'aria-hidden="true"' in index_html

    handbook_html = (SITE_DIST / "handbook" / "index.html").read_text(encoding="utf-8")
    # Starlight renders the logo img with an empty alt attribute (either alt="" or bare alt in minified HTML).
    logo_idx = handbook_html.find("logo.")
    assert logo_idx != -1, "expected logo asset in handbook HTML"
    img_start = handbook_html.rfind("<img", 0, logo_idx)
    img_end = handbook_html.find(">", logo_idx)
    assert img_start != -1 and img_end != -1
    img_slice = handbook_html[img_start:img_end]
    assert 'alt="interlock"' not in img_slice
    assert 'alt=""' in img_slice or " alt" in img_slice

    css_blob = "\n".join(p.read_text(encoding="utf-8") for p in (SITE_DIST / "_astro").glob("*.css"))
    for token in ("#92400e", "#78350f", "#fef3c7"):
        assert token in css_blob, f"built CSS missing {token}"
    assert "#b45309" not in css_blob.lower()
    assert "data-theme=light" in css_blob or "data-theme='light'" in css_blob
