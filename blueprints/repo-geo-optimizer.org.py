"""Reusable AI-Search / GEO & Repository Discoverability Optimization Team (`repo-geo-optimizer`) in persona-org v0.3.0 OrgDSL.

Automates Generative Engine Optimization (GEO), non-JS crawler parity, structured Schema.org JSON-LD,
and citation discoverability for open-source ML benchmark repositories (verified on CodeAsModel-Bench).

Architecture (5 specialist roles + 3 deterministic Gates + Parallel dual-track build):
  1. `geo_crawler_eng`  : Track A Builder — owns `scripts/build_geo_files.py`, `llms.txt`, `docs/llms.txt`,
                          `docs/llms-full.txt`, `docs/robots.txt`, `docs/sitemap.xml`, and `CITATION.cff`.
  2. `geo_semantic_eng` : Track B Builder — owns `leaderboard/build_leaderboard.py` SSR non-JS HTML tables,
                          Schema.org JSON-LD (`SoftwareSourceCode`, `Dataset`, `FAQPage`), canonical/OG tags,
                          and `README.md` Direct-Answer FAQ.
  3. `geo_auditor`      : Cold-start blind fact-check & non-JS crawler referee (`blind=True`,
                          `distinct_from=[geo_crawler_eng, geo_semantic_eng]`) auditing zero hallucinated
                          metrics and strict non-JS HTML parity.
  4. `geo_chair`        : GEO Strategist & Spec Owner (advisor) authoring `GEO_SPEC.md` and triaging blind
                          audit + deterministic gate outputs into `REVISION_PLAN`, `READY_TO_SHIP`, or `KILL`.
  5. `geo_release_ops`  : Distribution & Release Integrator executing final rebuilds, verifying
                          `scripts/audit_geo.py` + `scripts/validate_repo.py`, and preparing GitHub Topics &
                          Release notes.
"""

project = Project(
    "AI-Search / GEO & Repository Discoverability Studio: Optimize CodeAsModel-Bench for LLM Crawlers, Non-JS Indexing, Schema.org JSON-LD, and Academic Citation",
    project_id="repo-geo-optimizer",
    name="Repo GEO Optimizer (Dual-Track Crawler/Semantic Build + Deterministic GEO Audit Gate + Cold Blind Fact-Check)",
    domain="ai-search-geo-optimization",
    team="repo-geo-optimizer",
    budget_usd=15.0,
    max_per_run_usd=2.0,
    max_iterations=18,
    acceptance_criteria=[
        "Root `llms.txt`, `docs/llms.txt`, and `docs/llms-full.txt` conform to the llms.txt specification (`# ` title, `> ` summary blockquote, >= 3 `## ` sections) and cover all 13 benchmarks from `docs/entries.json` with zero hallucinated metrics.",
        "`docs/robots.txt` explicitly allows GPTBot, OAI-SearchBot, PerplexityBot, ClaudeBot, and Google-Extended and declares a valid `Sitemap:` URL.",
        "`docs/sitemap.xml` is valid XML and every listed GitHub Pages URL resolves to an existing file in `docs/`.",
        "`CITATION.cff` conforms to CFF 1.2.0 with required keys (`cff-version`, `title`, `authors`, `version`, `repository-code`, `license`).",
        "`docs/index.html` includes canonical link, `og:image`, valid JSON-LD (`SoftwareSourceCode`, `Dataset`, `FAQPage`), and SSR non-JS HTML containing `<table>` and all 13 benchmark names after stripping `<script>` and `<style>` blocks.",
        "`README.md` references `llms.txt` and `CITATION.cff` and provides a Direct-Answer FAQ section grounded in `docs/entries.json`.",
        "Both deterministic gates (`scripts/validate_repo.py` and `scripts/audit_geo.py`) exit 0 and cold blind `geo_auditor` signs off with 0 P0 factual or crawler-parity defects.",
    ],
    tags={"domain": "developer-relations", "task": "geo-ai-search", "paradigm": "code-as-model"},
)

# 1. Specialist GEO Team (5 distinct roles with strict Track A / Track B ownership and blind auditing)
geo_crawler_eng = Person.use(
    "geo_crawler_eng",
    Persona.geo_crawler_eng,
    name="Track A Builder (GEO Crawler & Citation Engineer)",
    role_type="builder",
    write=True,
    skills=["verified-engineering-loop", "literature-and-citations"],
    objective="deliver_spec_compliant_llm_crawler_and_citation_artifacts",
    error_aversion="prefer_source_verified_metrics_over_paraphrased_claims",
    mission="Build and maintain `scripts/build_geo_files.py` to deterministically generate `llms.txt`, `docs/llms.txt`, `docs/llms-full.txt`, `docs/robots.txt`, `docs/sitemap.xml`, and `CITATION.cff` directly from `docs/entries.json` with zero hardcoded drift; record generation notes in private scratchpad.",
)

geo_semantic_eng = Person.use(
    "geo_semantic_eng",
    Persona.geo_semantic_eng,
    name="Track B Builder (Semantic SSR & Direct-Answer Engineer)",
    role_type="builder",
    write=True,
    skills=["verified-engineering-loop", "evidence-storytelling", "de-ai-polish"],
    objective="maximize_non_js_html_parity_and_structured_schema_coverage",
    error_aversion="prefer_strict_non_js_parity_over_client_only_rendering",
    mission="Update `leaderboard/build_leaderboard.py` to emit canonical URL, `og:image`, Schema.org JSON-LD (`SoftwareSourceCode`, `Dataset`, `FAQPage`), and full SSR non-JS HTML tables covering all 13 benchmarks in `docs/index.html`, and add a grounded Direct-Answer FAQ referencing `llms.txt` and `CITATION.cff` in `README.md`; record rationale in private scratchpad.",
)

geo_auditor = Person.use(
    "geo_auditor",
    Persona.geo_auditor,
    name="Cold Blind GEO Fact-Check & Non-JS Crawler Referee",
    role_type="referee",
    blind=True,
    distinct_from=[geo_crawler_eng, geo_semantic_eng],
    validators=["evidence_anchor_required"],
    skills=["code-and-security-audit", "scientific-eval-forensics"],
    objective="detect_hallucinated_metrics_and_non_js_crawler_blindspots",
    error_aversion="prefer_false_positive_over_missed_flaw",
    mission="Audit all generated GEO artifacts, `docs/index.html` with scripts/styles stripped, JSON-LD blocks, `README.md`, and deterministic `out/geo_audit.json` cold against `docs/entries.json`; flag any hallucinated benchmark scores, broken sitemap URLs, blocked AI bots, or non-JS HTML parity gaps anchored to exact lines.",
)

geo_chair = Person.use(
    "geo_chair",
    Persona.geo_chair,
    name="GEO Strategist & Spec Owner (Chair)",
    role_type="advisor",
    write=True,
    distinct_from=[geo_crawler_eng, geo_semantic_eng],
    skills=["spec-and-architecture-design", "scientific-eval-forensics"],
    verdicts=["REVISION_PLAN", "READY_TO_SHIP", "KILL"],
    objective="align_parallel_geo_tracks_and_enforce_zero_defect_release_bar",
    error_aversion="prefer_extra_verification_round_over_unverified_ship",
    mission="Author and maintain `GEO_SPEC.md` defining exact crawler, SSR, JSON-LD, citation, and FAQ acceptance criteria, then triage deterministic gate reports, cold blind `geo_auditor` findings, and builder scratchpads into `REVISION_PLAN`, `READY_TO_SHIP`, or `KILL`.",
)

geo_release_ops = Person.use(
    "geo_release_ops",
    Persona.geo_release_ops,
    name="Distribution & Release Integrator (GEO Release Ops)",
    role_type="builder",
    write=True,
    skills=["verified-engineering-loop", "evidence-storytelling"],
    objective="produce_reproducible_release_bundle_and_distribution_metadata",
    error_aversion="prefer_clean_rebuild_verification_over_stale_artifacts",
    mission="Execute the Chair's finalization instructions, run clean rebuilds of leaderboard and GEO artifacts, verify both `scripts/validate_repo.py` and `scripts/audit_geo.py` pass cleanly, and prepare GitHub Topics and release notes in `RELEASE_NOTES.md`.",
)

# 2. Isolated Blackboard Slots (strict non-overlapping Track A vs Track B write boundaries)
geo_spec = Slot(
    "geo_spec",
    "GEO_SPEC.md",
    write=[geo_chair],
    read=[geo_crawler_eng, geo_semantic_eng, geo_auditor, geo_chair, geo_release_ops],
    format="markdown",
)

# Track A slots (owned by geo_crawler_eng)
build_geo_script = Slot(
    "build_geo_script",
    "scripts/build_geo_files.py",
    write=[geo_crawler_eng],
    read=[geo_auditor, geo_chair, geo_release_ops],
    format="text",
)
llms_txt = Slot(
    "llms_txt",
    "llms.txt",
    write=[geo_crawler_eng],
    read=[geo_auditor, geo_chair, geo_release_ops],
    format="markdown",
)
docs_llms_txt = Slot(
    "docs_llms_txt",
    "docs/llms.txt",
    write=[geo_crawler_eng],
    read=[geo_auditor, geo_chair, geo_release_ops],
    format="markdown",
)
llms_full_txt = Slot(
    "llms_full_txt",
    "docs/llms-full.txt",
    write=[geo_crawler_eng],
    read=[geo_auditor, geo_chair, geo_release_ops],
    format="markdown",
)
robots_txt = Slot(
    "robots_txt",
    "docs/robots.txt",
    write=[geo_crawler_eng],
    read=[geo_auditor, geo_chair, geo_release_ops],
    format="text",
)
sitemap_xml = Slot(
    "sitemap_xml",
    "docs/sitemap.xml",
    write=[geo_crawler_eng],
    read=[geo_auditor, geo_chair, geo_release_ops],
    format="text",
)
citation_cff = Slot(
    "citation_cff",
    "CITATION.cff",
    write=[geo_crawler_eng],
    read=[geo_auditor, geo_chair, geo_release_ops],
    format="text",
)
scratch_track_a = Slot(
    "scratch_track_a",
    "notes_geo_track_a.md",
    write=[geo_crawler_eng],
    read=[geo_chair, geo_release_ops],
    blind_hidden=True,
    format="markdown",
)

# Track B slots (owned by geo_semantic_eng)
build_leaderboard_script = Slot(
    "build_leaderboard_script",
    "leaderboard/build_leaderboard.py",
    write=[geo_semantic_eng],
    read=[geo_auditor, geo_chair, geo_release_ops],
    format="text",
)
leaderboard_html = Slot(
    "leaderboard_html",
    "docs/index.html",
    write=[geo_semantic_eng],
    read=[geo_auditor, geo_chair, geo_release_ops],
    format="text",
)
readme_md = Slot(
    "readme_md",
    "README.md",
    write=[geo_semantic_eng],
    read=[geo_auditor, geo_chair, geo_release_ops],
    format="markdown",
)
scratch_track_b = Slot(
    "scratch_track_b",
    "notes_geo_track_b.md",
    write=[geo_semantic_eng],
    read=[geo_chair, geo_release_ops],
    blind_hidden=True,
    format="markdown",
)

# Deterministic gate reports & release deliverable
geo_audit_rep = Slot(
    "geo_audit_report",
    "out/geo_audit.json",
    read=[geo_auditor, geo_chair, geo_release_ops],
    format="json",
)
repo_validate_rep = Slot(
    "repo_validate_report",
    "out/validate_repo.json",
    read=[geo_auditor, geo_chair, geo_release_ops],
    format="json",
)
geo_final_rep = Slot(
    "geo_final_report",
    "out/geo_audit_final.json",
    read=[geo_chair, geo_release_ops, geo_auditor],
    format="json",
)
release_notes = Slot(
    "release_notes",
    "RELEASE_NOTES.md",
    write=[geo_release_ops],
    read=[geo_chair, geo_release_ops, geo_auditor],
    format="markdown",
)

# 3. Deterministic Verification Gates
gate_repo_validate = Gate(
    "gate_repo_validate",
    cmd="python3 scripts/validate_repo.py",
    cwd=".",
    output_slot=repo_validate_rep,
    timeout_sec=180,
)
gate_geo_audit = Gate(
    "gate_geo_audit",
    cmd="python3 scripts/audit_geo.py --json-out out/geo_audit.json",
    cwd=".",
    output_slot=geo_audit_rep,
    timeout_sec=120,
)
gate_geo_final = Gate(
    "gate_geo_final",
    cmd="python3 scripts/audit_geo.py --json-out out/geo_audit_final.json",
    cwd=".",
    output_slot=geo_final_rep,
    timeout_sec=120,
)

# 4. Dual-Track Parallel Build -> Deterministic Gates -> Cold Blind Audit -> Chair Triage -> Release Ops
workflow = Loop(
    name="repo_geo_optimization_cycle",
    max_rounds=3,
    human_gate=["READY_TO_SHIP", "KILL"],
    stop_on=["READY_TO_SHIP", "KILL"],
    steps=[
        geo_chair.handoff(
            reads=[readme_md],
            must_modify=[geo_spec],
        ),
        Parallel(
            geo_crawler_eng.handoff(
                reads=[geo_spec],
                must_modify=[
                    build_geo_script,
                    llms_txt,
                    docs_llms_txt,
                    llms_full_txt,
                    robots_txt,
                    sitemap_xml,
                    citation_cff,
                    scratch_track_a,
                ],
            ),
            geo_semantic_eng.handoff(
                reads=[geo_spec],
                must_modify=[
                    build_leaderboard_script,
                    leaderboard_html,
                    readme_md,
                    scratch_track_b,
                ],
            ),
        ),
        gate_repo_validate.check(),
        gate_geo_audit.check(),
        geo_auditor.blind_review(
            reads=[
                geo_spec,
                llms_txt,
                docs_llms_txt,
                llms_full_txt,
                robots_txt,
                sitemap_xml,
                citation_cff,
                leaderboard_html,
                readme_md,
                geo_audit_rep,
                repo_validate_rep,
            ],
        ),
        geo_chair.verdict(
            reads=[
                geo_spec,
                llms_txt,
                docs_llms_txt,
                llms_full_txt,
                robots_txt,
                sitemap_xml,
                citation_cff,
                leaderboard_html,
                readme_md,
                geo_audit_rep,
                repo_validate_rep,
                scratch_track_a,
                scratch_track_b,
                release_notes,
                geo_final_rep,
                "decisions",
            ],
        ),
        geo_release_ops.evidence_rebuttal(
            reads=[
                geo_spec,
                geo_audit_rep,
                repo_validate_rep,
                scratch_track_a,
                scratch_track_b,
                release_notes,
                "decisions",
            ],
            must_modify=[release_notes],
        ),
        gate_repo_validate.check(),
        gate_geo_final.check(),
    ],
)
