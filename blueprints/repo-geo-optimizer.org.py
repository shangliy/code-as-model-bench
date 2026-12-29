"""Reusable AI-Search / GEO & Repository Discoverability Team (`repo-geo-optimizer`) in persona-org v0.3.0 OrgDSL.

Cross-squad zero-copy team combining:
  - GEO & AI Search (`geo_crawler_eng`, `geo_semantic_eng`)
  - GTM & DevRel (`brand_lead`, `gtm_operator`, `skeptic_dev` — Cynic HackerNews)
  - Software Dev (`rev_code` — Cold-Audit Blind Code Referee)

Automates Generative Engine Optimization (GEO), non-JS crawler parity, Schema.org JSON-LD,
`llms.txt` / `llms-full.txt`, academic citation metadata, and cynical Hacker News anti-hype pre-launch review.
Verified end-to-end on CodeAsModel-Bench v2.0.0 (7/7 `audit_geo.py` PASS, 8/8 HTTP 200 GPTBot check).
"""

project = Project(
    "AI-Search / GEO & Repository Discoverability Studio: Optimize Open-Source Repositories for LLM Crawlers, Non-JS Indexing, Schema.org JSON-LD, Academic Citation & Anti-Hype Launch",
    project_id="repo-geo-optimizer",
    name="Repo GEO Optimizer (Cross-Squad Crawler/SSR Build + Deterministic GEO Audit + Dual Blind Code & HN Critics)",
    domain="ai-search-geo-optimization",
    team="repo-geo-optimizer",
    budget_usd=15.0,
    max_per_run_usd=2.0,
    max_iterations=18,
    acceptance_criteria=[
        "Root `llms.txt`, `docs/llms.txt`, and `docs/llms-full.txt` conform to llmstxt.org (`# ` title, `> ` summary blockquote, >= 3 `## ` sections) generated directly from canonical JSON with zero drift.",
        "`docs/robots.txt` explicitly allows GPTBot, OAI-SearchBot, PerplexityBot, ClaudeBot, and Google-Extended and declares a valid `Sitemap:` URL.",
        "`docs/sitemap.xml` is valid XML and every listed URL resolves to an existing static file in `docs/`.",
        "`CITATION.cff` conforms to CFF 1.2.0 with required academic metadata keys.",
        "`docs/index.html` includes canonical link, `og:image`, valid JSON-LD (`SoftwareSourceCode`, `Dataset`, `FAQPage`), and pre-rendered SSR non-JS HTML containing semantic `<table>` coverage of all benchmarks.",
        "`README.md` references `llms.txt` and `CITATION.cff`, provides a grounded Direct-Answer FAQ section, and passes Cynic HackerNews (`skeptic_dev`) anti-hype & proof-trace audit.",
        "Both deterministic gates (`scripts/validate_repo.py` and `scripts/audit_geo.py`) exit 0 and both blind referees (`rev_code` + `skeptic_dev`) sign off with 0 P0 defects.",
    ],
    tags={"domain": "developer-relations", "task": "geo-ai-search", "paradigm": "open-source-growth"},
)

# 1. Cross-squad zero-copy recruitment of 6 calibrated global persona-pool experts
geo_crawler_eng = Person.use(
    "geo_crawler_eng",
    Persona.geo_crawler_eng,
    name="Dr. Crawler Index (AI-Search & Machine-Readability Engineer)",
    role_type="builder",
    write=True,
    skills=["geo-ai-search-ops", "verified-engineering-loop", "spec-and-architecture-design"],
    objective="deliver_spec_compliant_llm_crawler_and_citation_artifacts",
    error_aversion="prefer_source_verified_metrics_over_paraphrased_claims",
    mission="Build and maintain `scripts/build_geo_files.py` to deterministically generate `llms.txt`, `docs/llms.txt`, `docs/llms-full.txt`, `docs/robots.txt`, `docs/sitemap.xml`, and `CITATION.cff` directly from canonical JSON with zero hardcoded drift.",
)

geo_semantic_eng = Person.use(
    "geo_semantic_eng",
    Persona.geo_semantic_eng,
    name="Dr. Semantic SSR (Non-JS HTML, JSON-LD & Direct-Answer SEO Engineer)",
    role_type="builder",
    write=True,
    skills=["geo-ai-search-ops", "evidence-storytelling", "verified-engineering-loop"],
    objective="maximize_non_js_html_parity_and_structured_schema_coverage",
    error_aversion="prefer_strict_non_js_parity_over_client_only_rendering",
    mission="Update the static site builder to emit canonical URL, `og:image`, Schema.org JSON-LD (`SoftwareSourceCode`, `Dataset`, `FAQPage`), and pre-rendered SSR non-JS HTML tables, and add a grounded Direct-Answer FAQ referencing `llms.txt` and `CITATION.cff` in `README.md`.",
)

geo_auditor = Person.use(
    "rev_code",
    Persona.blind_reviewer,
    name="Dr. Cold-Audit Blind Code & GEO Referee",
    role_type="referee",
    blind=True,
    distinct_from=[geo_crawler_eng, geo_semantic_eng],
    validators=["evidence_anchor_required"],
    skills=["code-and-security-audit", "scientific-eval-forensics"],
    objective="detect_hallucinated_metrics_and_non_js_crawler_blindspots",
    error_aversion="prefer_false_positive_over_missed_flaw",
    mission="Audit all generated GEO artifacts, raw non-JS HTML, JSON-LD blocks, `README.md`, and deterministic `out/geo_audit.json` cold against canonical JSON; flag any hallucinated metrics, broken sitemap URLs, blocked AI bots, or non-JS parity gaps anchored to exact lines.",
)

hn_critic = Person.use(
    "skeptic_dev",
    Persona.skeptical_buyer,
    name="Cynic HackerNews (Cold-Start Anti-Hype & Launch Referee)",
    role_type="referee",
    blind=True,
    distinct_from=[geo_crawler_eng, geo_semantic_eng],
    validators=["evidence_anchor_required"],
    skills=["devrel-gtm-launch-playbook", "de-ai-polish"],
    objective="eliminate_ai_slop_hype_and_unverified_benchmark_claims",
    error_aversion="prefer_false_positive_over_missed_flaw",
    mission="Read README, FAQ answers, and release notes cold as a skeptical senior engineer on Hacker News; flag every hype buzzword, apples-to-oranges comparison, byte-accounting ambiguity, or missing reproducibility caveat with exact evidence anchors.",
)

geo_chair = Person.use(
    "brand_lead",
    Persona.brand_strategist,
    name="Sera Sharpclaim (Category Positioning & GEO Launch Chair)",
    role_type="advisor",
    write=True,
    distinct_from=[geo_crawler_eng, geo_semantic_eng],
    skills=["devrel-gtm-launch-playbook", "geo-ai-search-ops", "evidence-storytelling", "spec-and-architecture-design"],
    verdicts=["REVISION_PLAN", "READY_TO_SHIP", "KILL"],
    objective="align_parallel_geo_tracks_and_enforce_zero_defect_release_bar",
    error_aversion="prefer_extra_verification_round_over_unverified_ship",
    mission="Author `GEO_SPEC.md` defining exact crawler, SSR, JSON-LD, citation, and honest byte-accounting criteria, then triage deterministic gate reports and dual blind referee (`rev_code` + `skeptic_dev`) critiques into `REVISION_PLAN`, `READY_TO_SHIP`, or `KILL`.",
)

geo_release_ops = Person.use(
    "gtm_operator",
    Persona.gtm_operator,
    name="Milo Shipwire (GEO Distribution & Release Integrator)",
    role_type="builder",
    write=True,
    skills=["devrel-gtm-launch-playbook", "geo-ai-search-ops", "de-ai-polish", "evidence-storytelling"],
    objective="produce_reproducible_release_bundle_and_distribution_metadata",
    error_aversion="prefer_clean_rebuild_verification_over_stale_artifacts",
    mission="Execute the Chair's finalization plan, run clean rebuilds of leaderboard and GEO artifacts, verify both `scripts/validate_repo.py` and `scripts/audit_geo.py` pass cleanly, and author zero-slop release notes in `RELEASE_NOTES.md`.",
)

# 2. Isolated Blackboard Slots
geo_spec = Slot("geo_spec", "GEO_SPEC.md", write=[geo_chair], read=[geo_crawler_eng, geo_semantic_eng, geo_auditor, hn_critic, geo_chair, geo_release_ops], format="markdown")

build_geo_script = Slot("build_geo_script", "scripts/build_geo_files.py", write=[geo_crawler_eng], read=[geo_auditor, geo_chair, geo_release_ops], format="text")
llms_txt = Slot("llms_txt", "llms.txt", write=[geo_crawler_eng], read=[geo_auditor, hn_critic, geo_chair, geo_release_ops], format="markdown")
docs_llms_txt = Slot("docs_llms_txt", "docs/llms.txt", write=[geo_crawler_eng], read=[geo_auditor, geo_chair, geo_release_ops], format="markdown")
llms_full_txt = Slot("llms_full_txt", "docs/llms-full.txt", write=[geo_crawler_eng], read=[geo_auditor, geo_chair, geo_release_ops], format="markdown")
robots_txt = Slot("robots_txt", "docs/robots.txt", write=[geo_crawler_eng], read=[geo_auditor, geo_chair, geo_release_ops], format="text")
sitemap_xml = Slot("sitemap_xml", "docs/sitemap.xml", write=[geo_crawler_eng], read=[geo_auditor, geo_chair, geo_release_ops], format="text")
citation_cff = Slot("citation_cff", "CITATION.cff", write=[geo_crawler_eng], read=[geo_auditor, geo_chair, geo_release_ops], format="text")
scratch_track_a = Slot("scratch_track_a", "notes_geo_track_a.md", write=[geo_crawler_eng], read=[geo_chair, geo_release_ops], blind_hidden=True, format="markdown")

build_leaderboard_script = Slot("build_leaderboard_script", "leaderboard/build_leaderboard.py", write=[geo_semantic_eng], read=[geo_auditor, geo_chair, geo_release_ops], format="text")
leaderboard_html = Slot("leaderboard_html", "docs/index.html", write=[geo_semantic_eng], read=[geo_auditor, hn_critic, geo_chair, geo_release_ops], format="text")
readme_md = Slot("readme_md", "README.md", write=[geo_semantic_eng], read=[geo_auditor, hn_critic, geo_chair, geo_release_ops], format="markdown")
scratch_track_b = Slot("scratch_track_b", "notes_geo_track_b.md", write=[geo_semantic_eng], read=[geo_chair, geo_release_ops], blind_hidden=True, format="markdown")

geo_audit_rep = Slot("geo_audit_report", "out/geo_audit.json", read=[geo_auditor, hn_critic, geo_chair, geo_release_ops], format="json")
repo_validate_rep = Slot("repo_validate_report", "out/validate_repo.json", read=[geo_auditor, hn_critic, geo_chair, geo_release_ops], format="json")
geo_final_rep = Slot("geo_final_report", "out/geo_audit_final.json", read=[geo_chair, geo_release_ops, geo_auditor, hn_critic], format="json")
release_notes = Slot("release_notes", "RELEASE_NOTES.md", write=[geo_release_ops], read=[geo_chair, geo_release_ops, geo_auditor, hn_critic], format="markdown")

# 3. Deterministic Verification Gates
gate_repo_validate = Gate("gate_repo_validate", cmd="python3 scripts/validate_repo.py", cwd=".", output_slot=repo_validate_rep, timeout_sec=180)
gate_geo_audit = Gate("gate_geo_audit", cmd="python3 scripts/audit_geo.py --json-out out/geo_audit.json", cwd=".", output_slot=geo_audit_rep, timeout_sec=120)
gate_geo_final = Gate("gate_geo_final", cmd="python3 scripts/audit_geo.py --json-out out/geo_audit_final.json", cwd=".", output_slot=geo_final_rep, timeout_sec=120)

# 4. Dual-Track Parallel Build -> Deterministic Gates -> Parallel Blind Code + HN Critique -> Chair Triage -> Release Ops
workflow = Loop(
    name="repo_geo_optimization_cycle",
    max_rounds=3,
    human_gate=["READY_TO_SHIP", "KILL"],
    stop_on=["READY_TO_SHIP", "KILL"],
    steps=[
        geo_chair.handoff(reads=[readme_md], must_modify=[geo_spec]),
        Parallel(
            geo_crawler_eng.handoff(
                reads=[geo_spec],
                must_modify=[build_geo_script, llms_txt, docs_llms_txt, llms_full_txt, robots_txt, sitemap_xml, citation_cff, scratch_track_a],
            ),
            geo_semantic_eng.handoff(
                reads=[geo_spec],
                must_modify=[build_leaderboard_script, leaderboard_html, readme_md, scratch_track_b],
            ),
        ),
        gate_repo_validate.check(),
        gate_geo_audit.check(),
        Parallel(
            geo_auditor.blind_review(
                reads=[geo_spec, llms_txt, docs_llms_txt, llms_full_txt, robots_txt, sitemap_xml, citation_cff, leaderboard_html, readme_md, geo_audit_rep, repo_validate_rep],
            ),
            hn_critic.blind_review(
                reads=[geo_spec, llms_txt, leaderboard_html, readme_md, geo_audit_rep, repo_validate_rep],
            ),
        ),
        geo_chair.verdict(
            reads=[geo_spec, llms_txt, docs_llms_txt, llms_full_txt, robots_txt, sitemap_xml, citation_cff, leaderboard_html, readme_md, geo_audit_rep, repo_validate_rep, scratch_track_a, scratch_track_b, release_notes, geo_final_rep, "decisions"],
        ),
        geo_release_ops.evidence_rebuttal(
            reads=[geo_spec, geo_audit_rep, repo_validate_rep, scratch_track_a, scratch_track_b, release_notes, "decisions"],
            must_modify=[release_notes],
        ),
        gate_repo_validate.check(),
        gate_geo_final.check(),
    ],
)
