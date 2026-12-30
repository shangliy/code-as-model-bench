#!/usr/bin/env python3
"""Deterministic AI-Search / GEO & Repository Discoverability Auditor for CodeAsModel-Bench.

Self-contained Python 3.12 audit script (stdlib + optional PyYAML validation fallback) that
checks llms.txt, robots.txt, sitemap.xml, CITATION.cff, docs/index.html (canonical, og:image,
JSON-LD, and non-JS SSR table parity), and README.md discoverability signals.

Prints a structured JSON summary to stdout (and optionally to --json-out PATH), exiting 0 on
PASS and 1 on any failure.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

try:
    import yaml  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - stdlib fallback for bare CI runners
    yaml = None

DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent
PAGES_BASE_URL = "https://shangliy.github.io/code-as-model-bench"

REQUIRED_LLMS_FILES = (
    "llms.txt",
    "docs/llms.txt",
    "docs/llms-full.txt",
)

REQUIRED_ROBOTS_BOTS = (
    "GPTBot",
    "OAI-SearchBot",
    "PerplexityBot",
    "ClaudeBot",
    "Google-Extended",
)

REQUIRED_CFF_KEYS = (
    "cff-version",
    "title",
    "authors",
    "version",
    "repository-code",
    "license",
)

REQUIRED_JSONLD_TYPES = (
    "SoftwareSourceCode",
    "Dataset",
    "FAQPage",
)


def _normalize_benchmark_text(text: str) -> str:
    """Unescape HTML entities and normalize multiplication sign for resilient exact matching."""
    return html.unescape(text).replace("\u00d7", "x")


def _find_missing_benchmarks(text: str, benchmark_names: list[str]) -> list[str]:
    norm_text = _normalize_benchmark_text(text)
    missing: list[str] = []
    for name in benchmark_names:
        if name not in text and _normalize_benchmark_text(name) not in norm_text:
            missing.append(name)
    return missing


def load_benchmark_names(repo_root: Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    entries_path = repo_root / "docs" / "entries.json"
    if not entries_path.is_file():
        return [], [f"Missing benchmark source file: {entries_path.relative_to(repo_root)}"]
    try:
        data = json.loads(entries_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [], [f"Invalid JSON in docs/entries.json: {exc}"]

    benchmarks = data.get("benchmarks", [])
    names = [str(b.get("name", "")).strip() for b in benchmarks if str(b.get("name", "")).strip()]
    if len(names) < 17:
        errors.append(f"Expected at least 17 benchmarks in docs/entries.json, found {len(names)}")
    return names, errors


def audit_llms_files(repo_root: Path, benchmark_names: list[str]) -> dict[str, Any]:
    errors: list[str] = []
    file_details: dict[str, Any] = {}

    for rel in REQUIRED_LLMS_FILES:
        path = repo_root / rel
        if not path.is_file():
            errors.append(f"Missing required file: {rel}")
            file_details[rel] = {"exists": False}
            continue

        raw = path.read_text(encoding="utf-8")
        text = raw.lstrip("\ufeff")
        starts_with_h1 = text.startswith("# ")
        has_blockquote = bool(re.search(r"(?m)^>\s+\S", text))
        h2_headings = re.findall(r"(?m)^##\s+\S.*", text)
        missing_benchmarks = _find_missing_benchmarks(text, benchmark_names)

        if not starts_with_h1:
            errors.append(f"{rel}: must start with '# ' H1 heading")
        if not has_blockquote:
            errors.append(f"{rel}: missing '> ' summary blockquote")
        if len(h2_headings) < 3:
            errors.append(f"{rel}: expected >= 3 '## ' sections, found {len(h2_headings)}")
        if missing_benchmarks:
            errors.append(
                f"{rel}: missing {len(missing_benchmarks)} benchmark name(s): {', '.join(missing_benchmarks)}"
            )

        file_details[rel] = {
            "exists": True,
            "bytes": len(raw.encode("utf-8")),
            "starts_with_h1": starts_with_h1,
            "has_blockquote": has_blockquote,
            "h2_section_count": len(h2_headings),
            "benchmarks_matched": len(benchmark_names) - len(missing_benchmarks),
            "benchmarks_total": len(benchmark_names),
            "missing_benchmarks": missing_benchmarks,
        }

    return {
        "passed": len(errors) == 0,
        "files": file_details,
        "errors": errors,
    }


def _parse_robots_stanzas(text: str) -> list[tuple[list[str], list[tuple[str, str]]]]:
    """Parse robots.txt into (user_agents, directives) stanzas per RFC 9309."""
    stanzas: list[tuple[list[str], list[tuple[str, str]]]] = []
    cur_agents: list[str] = []
    cur_rules: list[tuple[str, str]] = []

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            if cur_agents or cur_rules:
                stanzas.append((cur_agents, cur_rules))
                cur_agents = []
                cur_rules = []
            continue
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        key_l = key.strip().lower()
        val_s = val.strip()
        if key_l == "user-agent":
            if cur_rules:
                stanzas.append((cur_agents, cur_rules))
                cur_agents = []
                cur_rules = []
            cur_agents.append(val_s)
        elif key_l in ("allow", "disallow"):
            cur_rules.append((key_l, val_s))

    if cur_agents or cur_rules:
        stanzas.append((cur_agents, cur_rules))
    return stanzas


def audit_robots_txt(repo_root: Path) -> dict[str, Any]:
    rel = "docs/robots.txt"
    path = repo_root / rel
    errors: list[str] = []

    if not path.is_file():
        return {"passed": False, "exists": False, "errors": [f"Missing required file: {rel}"]}

    text = path.read_text(encoding="utf-8")
    stanzas = _parse_robots_stanzas(text)
    bot_status: dict[str, str] = {}

    for bot in REQUIRED_ROBOTS_BOTS:
        bot_l = bot.lower()
        matched_rules: list[tuple[str, str]] = []
        found_explicit = False
        for agents, rules in stanzas:
            if any(a.lower() == bot_l for a in agents):
                found_explicit = True
                matched_rules.extend(rules)

        if not found_explicit:
            bot_status[bot] = "missing"
            errors.append(f"{rel}: missing explicit User-agent stanza for {bot}")
            continue

        disallows_root = any(k == "disallow" and v == "/" for k, v in matched_rules)
        allows_root = any(
            (k == "allow" and v in ("/", "/*")) or (k == "disallow" and v == "")
            for k, v in matched_rules
        )
        if disallows_root:
            bot_status[bot] = "disallowed"
            errors.append(f"{rel}: {bot} is blocked by 'Disallow: /'")
        elif not allows_root:
            bot_status[bot] = "not_allowed"
            errors.append(f"{rel}: {bot} stanza must allow root ('Allow: /' or empty 'Disallow:')")
        else:
            bot_status[bot] = "allowed"

    sitemaps = re.findall(r"(?im)^Sitemap:\s*(\S+)", text)
    if not sitemaps:
        errors.append(f"{rel}: missing 'Sitemap:' directive")

    return {
        "passed": len(errors) == 0,
        "exists": True,
        "bots": bot_status,
        "sitemaps": sitemaps,
        "errors": errors,
    }


def audit_sitemap_xml(repo_root: Path) -> dict[str, Any]:
    rel = "docs/sitemap.xml"
    path = repo_root / rel
    docs_root = (repo_root / "docs").resolve()
    errors: list[str] = []

    if not path.is_file():
        return {"passed": False, "exists": False, "errors": [f"Missing required file: {rel}"]}

    raw = path.read_text(encoding="utf-8")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        return {"passed": False, "exists": True, "errors": [f"{rel}: invalid XML ({exc})"]}

    locs = [
        (elem.text or "").strip()
        for elem in root.iter()
        if elem.tag == "loc" or elem.tag.endswith("}loc")
    ]
    locs = [u for u in locs if u]
    if not locs:
        errors.append(f"{rel}: contains zero <loc> entries")

    resolved_urls: list[dict[str, Any]] = []
    expected_prefix = PAGES_BASE_URL.rstrip("/")

    for url in locs:
        parsed = urlparse(url)
        clean_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
        if clean_url == expected_prefix:
            rel_subpath = ""
        elif clean_url.startswith(expected_prefix + "/"):
            rel_subpath = clean_url[len(expected_prefix) + 1 :]
        else:
            errors.append(f"{rel}: URL does not match {expected_prefix}/<path>: {url}")
            resolved_urls.append({"url": url, "exists": False})
            continue

        if not rel_subpath or rel_subpath == "/":
            target_rel = "index.html"
        elif rel_subpath.endswith("/"):
            target_rel = rel_subpath + "index.html"
        else:
            target_rel = rel_subpath

        candidate = (docs_root / target_rel).resolve()
        try:
            candidate.relative_to(docs_root)
            in_docs = True
        except ValueError:
            in_docs = False

        exists = in_docs and candidate.is_file()
        if not exists:
            errors.append(f"{rel}: <loc> {url} maps to missing file docs/{target_rel}")
        resolved_urls.append({"url": url, "target": f"docs/{target_rel}", "exists": exists})

    return {
        "passed": len(errors) == 0,
        "exists": True,
        "url_count": len(locs),
        "urls": resolved_urls,
        "errors": errors,
    }


def audit_citation_cff(repo_root: Path) -> dict[str, Any]:
    rel = "CITATION.cff"
    path = repo_root / rel
    errors: list[str] = []

    if not path.is_file():
        return {"passed": False, "exists": False, "errors": [f"Missing required file: {rel}"]}

    text = path.read_text(encoding="utf-8")
    missing_raw_keys = [
        key for key in REQUIRED_CFF_KEYS if not re.search(rf"(?m)^{re.escape(key)}\s*:", text)
    ]
    for key in missing_raw_keys:
        errors.append(f"{rel}: missing required CFF 1.2.0 key '{key}:'")

    parsed_with_yaml = False
    if yaml is not None:
        parsed_with_yaml = True
        try:
            doc = yaml.safe_load(text)
        except Exception as exc:
            errors.append(f"{rel}: invalid YAML syntax ({exc})")
            doc = None

        if isinstance(doc, dict):
            for key in REQUIRED_CFF_KEYS:
                val = doc.get(key)
                if val is None or val == "" or val == []:
                    msg = f"{rel}: empty or missing YAML value for '{key}'"
                    if key not in missing_raw_keys:
                        errors.append(msg)
            cff_ver = str(doc.get("cff-version", "")).strip()
            if cff_ver and not cff_ver.startswith("1.2"):
                errors.append(f"{rel}: expected cff-version 1.2.x, got {cff_ver!r}")
        elif doc is not None:
            errors.append(f"{rel}: top-level YAML document must be a mapping")
    else:
        m = re.search(r"(?m)^cff-version\s*:\s*['\"]?([^\s'\"]+)", text)
        if m and not m.group(1).startswith("1.2"):
            errors.append(f"{rel}: expected cff-version 1.2.x, got {m.group(1)!r}")

    return {
        "passed": len(errors) == 0,
        "exists": True,
        "yaml_parser_used": parsed_with_yaml,
        "missing_keys": missing_raw_keys,
        "errors": errors,
    }


def _collect_jsonld_types(node: Any, out: set[str]) -> None:
    if isinstance(node, dict):
        t = node.get("@type")
        if isinstance(t, str) and t.strip():
            out.add(t.strip())
        elif isinstance(t, list):
            for item in t:
                if isinstance(item, str) and item.strip():
                    out.add(item.strip())
        for val in node.values():
            _collect_jsonld_types(val, out)
    elif isinstance(node, list):
        for item in node:
            _collect_jsonld_types(item, out)


def audit_index_html(repo_root: Path, benchmark_names: list[str]) -> dict[str, Any]:
    rel = "docs/index.html"
    path = repo_root / rel
    errors: list[str] = []

    if not path.is_file():
        return {"passed": False, "exists": False, "errors": [f"Missing required file: {rel}"]}

    raw = path.read_text(encoding="utf-8")

    # 1. Canonical link and og:image metadata
    has_canonical = bool(
        re.search(r'(?is)<link\b[^>]*\brel\s*=\s*["\']canonical["\'][^>]*>', raw)
    )
    has_og_image = bool(
        re.search(r'(?is)<meta\b[^>]*\bog:image\b[^>]*>', raw)
    )
    if not has_canonical:
        errors.append(f'{rel}: missing <link rel="canonical" ...>')
    if not has_og_image:
        errors.append(f"{rel}: missing og:image <meta> tag")

    # 2. JSON-LD extraction and schema @type verification
    jsonld_blocks = re.findall(
        r'(?is)<script\b[^>]*\btype\s*=\s*["\']application/ld\+json["\'][^>]*>(.*?)</script>',
        raw,
    )
    discovered_types: set[str] = set()
    if not jsonld_blocks:
        errors.append(f'{rel}: missing <script type="application/ld+json"> block')
    else:
        for idx, block in enumerate(jsonld_blocks, start=1):
            try:
                parsed = json.loads(block.strip())
            except json.JSONDecodeError as exc:
                errors.append(f"{rel}: invalid JSON-LD in block #{idx}: {exc}")
                continue
            _collect_jsonld_types(parsed, discovered_types)

        missing_types = [t for t in REQUIRED_JSONLD_TYPES if t not in discovered_types]
        if missing_types:
            errors.append(
                f"{rel}: JSON-LD missing required @type(s): {', '.join(missing_types)}"
            )

    # 3. Non-JS crawler parity: strip ALL <script> and <style> blocks
    non_js_html = re.sub(r"(?is)<script\b[^>]*>.*?</script>", " ", raw)
    non_js_html = re.sub(r"(?is)<style\b[^>]*>.*?</style>", " ", non_js_html)

    has_ssr_table = bool(re.search(r"(?i)<table\b", non_js_html))
    if not has_ssr_table:
        errors.append(f"{rel}: stripped non-JS HTML does not contain a <table> element")

    missing_benchmarks = _find_missing_benchmarks(non_js_html, benchmark_names)
    if missing_benchmarks:
        errors.append(
            f"{rel}: stripped non-JS HTML missing {len(missing_benchmarks)} benchmark name(s): "
            + ", ".join(missing_benchmarks)
        )

    return {
        "passed": len(errors) == 0,
        "exists": True,
        "has_canonical": has_canonical,
        "has_og_image": has_og_image,
        "jsonld_block_count": len(jsonld_blocks),
        "jsonld_types": sorted(discovered_types),
        "non_js_has_table": has_ssr_table,
        "non_js_benchmarks_matched": len(benchmark_names) - len(missing_benchmarks),
        "non_js_benchmarks_total": len(benchmark_names),
        "non_js_missing_benchmarks": missing_benchmarks,
        "errors": errors,
    }


def audit_readme(repo_root: Path) -> dict[str, Any]:
    rel = "README.md"
    path = repo_root / rel
    errors: list[str] = []

    if not path.is_file():
        return {"passed": False, "exists": False, "errors": [f"Missing required file: {rel}"]}

    text = path.read_text(encoding="utf-8")
    mentions_llms = "llms.txt" in text
    mentions_citation = "CITATION.cff" in text
    has_faq_section = bool(
        re.search(r"(?im)^#{1,6}\s+.*\b(FAQ|Frequently Asked Questions)\b", text)
    )

    if not mentions_llms:
        errors.append(f"{rel}: does not mention 'llms.txt'")
    if not mentions_citation:
        errors.append(f"{rel}: does not mention 'CITATION.cff'")
    if not has_faq_section:
        errors.append(f"{rel}: missing FAQ / Frequently Asked Questions heading")

    return {
        "passed": len(errors) == 0,
        "exists": True,
        "mentions_llms_txt": mentions_llms,
        "mentions_citation_cff": mentions_citation,
        "has_faq_section": has_faq_section,
        "errors": errors,
    }


def run_audit(repo_root: Path) -> dict[str, Any]:
    benchmark_names, bench_errors = load_benchmark_names(repo_root)

    checks: dict[str, Any] = {
        "entries_source": {
            "passed": len(bench_errors) == 0,
            "benchmark_count": len(benchmark_names),
            "benchmarks": benchmark_names,
            "errors": bench_errors,
        },
        "llms_txt": audit_llms_files(repo_root, benchmark_names),
        "robots_txt": audit_robots_txt(repo_root),
        "sitemap_xml": audit_sitemap_xml(repo_root),
        "citation_cff": audit_citation_cff(repo_root),
        "index_html": audit_index_html(repo_root, benchmark_names),
        "readme_md": audit_readme(repo_root),
    }

    all_errors: list[str] = []
    passed_checks = 0
    for check_res in checks.values():
        if check_res["passed"]:
            passed_checks += 1
        all_errors.extend(check_res.get("errors", []))

    return {
        "status": "PASS" if not all_errors else "FAIL",
        "repo_root": str(repo_root),
        "summary": {
            "checks_passed": passed_checks,
            "checks_total": len(checks),
            "error_count": len(all_errors),
        },
        "checks": checks,
        "errors": all_errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit CodeAsModel-Bench AI-Search / GEO & Repository Discoverability artifacts."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="Path to repository root (default: parent of scripts/).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write the structured JSON audit report.",
    )
    args = parser.parse_args(argv)

    report = run_audit(args.repo_root.resolve())
    serialized = json.dumps(report, indent=2, ensure_ascii=False)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(serialized + "\n", encoding="utf-8")

    print(serialized)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
