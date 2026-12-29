"""Reusable Recommender Systems Code-as-Model Team (`recsys-code-ranker`) in persona-org v0.3.0 OrgDSL.

Applies the LLM Code-as-Model synthesis paradigm to traditional Recommender Systems (verified on both
MovieLens-100K and MovieLens-1M with 1,000,209 timestamped interactions): replaces heavy SGD/neural
training loops with compact, auditable pure-NumPy/SciPy closed-form & symbolic scoring programs under
strict chronological per-user holdouts.

Architecture (6 zero-copy persona-pool roles + 3 deterministic Gates + 3 Parallel stages):
  1. `ml_synth_compact`  (`synth_spectral`) : Track A — Ultra-compact closed-form spectral inverse ranker (Sparse User-Normalized Temporal EASE^R).
  2. `ml_synth_analytic` (`synth_analytic`) : Track B — Interpretable symbolic multi-signal ranker (IUF asymmetric temporal co-occurrence + genre/era prior).
  3. `ml_pareto_judge`   (`pareto_judge`)   : Cold-start blind TOURNAMENT_JUDGE comparing Track A vs Track B on NDCG@10 x TailRecall@10 x Coverage x Bytes x Latency.
  4. `rev_code`          (`leak_auditor`)   : Cold-start blind forensic critic auditing temporal leakage, seen-item masking, popularity hacks, and AST hygiene.
  5. `ml_pareto_chair`   (`pareto_chair`)   : Chief ML Systems Chair triaging blind tournament & forensic findings into surgical revision or hybrid-fusion plans.
  6. `auto_researcher`   (`hybrid_builder`) : Fact-locked integrator executing EVIDENCE_REBUTTAL to ship `final_solution.py` verified by `gate_recsys_final`.
"""

project = Project(
    "Recommender Systems Code-as-Model Studio: Synthesize Pure-NumPy/SciPy Closed-Form & Symbolic Top-K Rankers Under Strict Chronological Evaluation",
    project_id="recsys-code-ranker",
    name="RecSys Code-as-Model Studio (Dual-Track Spectral/Symbolic Synthesis + Blind Pareto Tournament + Temporal Leakage Gates)",
    domain="ml-recsys-code-synthesis",
    team="recsys-code-ranker",
    budget_usd=25.0,
    max_per_run_usd=2.5,
    max_iterations=24,
    acceptance_criteria=[
        "Zero heavy ML/RecSys frameworks (no torch/implicit/lightfm/sklearn/surprise) inside ranking code (AST-verified pure NumPy/SciPy).",
        "Strict chronological per-user split (70% train / 10% val / 20% held-out test) with hard max_train_ts <= min_val_ts <= min_test_ts assertion and full-catalog all-item ranking.",
        "Beats MostPopular, Cosine Item-kNN, and Truncated SVD on held-out chronological test NDCG@10 and Recall@10.",
        "Passes anti-popularity-collapse guardrails: CatalogCoverage@10 >= 15% and strong TailRecall@10 on bottom-80% popularity items.",
        "Both cold blind critics (`pareto_judge` via TOURNAMENT_JUDGE and `leak_auditor` via BLIND_REVIEW) sign off with 0 P0 temporal leakage or Goodhart defects.",
    ],
    tags={"domain": "traditional-ml", "task": "recommender-systems", "paradigm": "code-as-model"},
)

# 1. Zero-copy recruitment of 6 calibrated global persona-pool experts
synth_spectral = Person.use(
    "ml_synth_compact",
    Persona.synth_spectral,
    name="Dr. Compact Spectral (Ultra-Compact & Closed-Form ML Synthesizer)",
    role_type="builder",
    write=True,
    skills=["code-as-model-ml", "verified-engineering-loop", "scientific-eval-forensics"],
    objective="discover_ultra_compact_closed_form_spectral_ranker",
    error_aversion="prefer_analytic_closed_form_solvers_over_opaque_sgd",
    mission="Synthesize an ultra-compact pure-NumPy/SciPy closed-form spectral ranker (sparse user-normalized temporal EASE^R / Gram inverse) tuned strictly on chronological validation split with zero test access.",
)

synth_analytic = Person.use(
    "ml_synth_analytic",
    Persona.synth_analytic,
    name="Dr. Inductive Bias (Interpretable Feature & Symbolic ML Synthesizer)",
    role_type="builder",
    write=True,
    skills=["code-as-model-ml", "verified-engineering-loop", "scientific-eval-forensics"],
    objective="synthesize_interpretable_recency_and_debiasing_scoring_program",
    error_aversion="prefer_explicit_popularity_debiasing_and_tail_lift_over_head_bias",
    mission="Synthesize an interpretable sparse pure-NumPy/SciPy scoring formula combining exponential user recency decay, Inverse User Frequency, asymmetric popularity exponents, and genre/release-era content priors strictly on train/val splits.",
)

pareto_judge = Person.use(
    "ml_pareto_judge",
    Persona.pareto_judge,
    name="Dr. Pareto Referee (Cold Blind ML Tournament Judge)",
    role_type="referee",
    blind=True,
    distinct_from=[synth_spectral, synth_analytic],
    validators=["evidence_anchor_required"],
    skills=["code-as-model-ml", "scientific-eval-forensics"],
    objective="select_or_synthesize_pareto_optimal_recsys_program",
    error_aversion="prefer_false_positive_over_missed_flaw",
    mission="Compare anonymized Track A and Track B ranker code and deterministic gate JSONs cold on NDCG@10 (with 95% CI), Recall@10, TailRecall@10, CatalogCoverage@10, code bytes, and latency; emit SELECT_A, SELECT_B, SYNTHESIZE_HYBRID, or REJECT_BOTH.",
)

leak_auditor = Person.use(
    "rev_code",
    Persona.blind_reviewer,
    name="Dr. Cold-Audit Blind Code Reviewer",
    role_type="referee",
    blind=True,
    distinct_from=[synth_spectral, synth_analytic],
    validators=["evidence_anchor_required"],
    skills=["code-and-security-audit", "scientific-eval-forensics"],
    objective="detect_temporal_leakage_seen_item_bugs_and_popularity_hacking",
    error_aversion="prefer_false_positive_over_missed_flaw",
    mission="Audit candidate RecSys code and gate JSONs cold for temporal lookahead leakage, unmasked seen items, popularity-collapse shortcuts, NaN/Inf instability, non-determinism, or forbidden framework imports.",
)

pareto_chair = Person.use(
    "ml_pareto_chair",
    Persona.pareto_chair,
    name="Prof. ML Systems Chair (Pareto Synthesis & Triage Lead)",
    role_type="advisor",
    distinct_from=[synth_spectral, synth_analytic],
    skills=["code-as-model-ml", "scientific-eval-forensics", "spec-and-architecture-design"],
    verdicts=["REVISION_PLAN", "HYBRID_PLAN", "READY_TO_SHIP", "KILL"],
    mission="Synthesize cold tournament verdicts, leakage audit findings, deterministic gate JSONs, and builder scratchpads into surgical next-round fixes or a calibrated hybrid fusion plan; gate READY_TO_SHIP on full Pareto dominance.",
)

hybrid_builder = Person.use(
    "auto_researcher",
    Persona.phd_student,
    name="Dr. AutoResearch (Fact-Locked Hybrid RecSys Integrator)",
    role_type="builder",
    write=True,
    skills=["code-as-model-ml", "verified-engineering-loop", "scientific-eval-forensics"],
    mission="Execute the Chair's hybrid fusion or revision plan in final_solution.py using strictly validation-calibrated row-normalized blending, verified by the immutable chronological gate.",
)

# 2. Isolated Blackboard Slots
task_spec = Slot("task_spec", "SPEC.md", write=[pareto_chair], read=[synth_spectral, synth_analytic, pareto_judge, leak_auditor, pareto_chair, hybrid_builder], format="markdown")
cand_a = Slot("cand_a", "candidate_a_spectral_ease.py", write=[synth_spectral], read=[pareto_judge, leak_auditor, pareto_chair, hybrid_builder], format="text")
cand_b = Slot("cand_b", "candidate_b_symbolic_ranker.py", write=[synth_analytic], read=[pareto_judge, leak_auditor, pareto_chair, hybrid_builder], format="text")
gate_a_rep = Slot("gate_a_report", "out/gate_a.json", read=[pareto_judge, leak_auditor, pareto_chair, hybrid_builder], format="json")
gate_b_rep = Slot("gate_b_report", "out/gate_b.json", read=[pareto_judge, leak_auditor, pareto_chair, hybrid_builder], format="json")
final_sol = Slot("final_solution", "final_solution.py", write=[hybrid_builder], read=[pareto_chair, hybrid_builder, leak_auditor], format="text")
final_rep = Slot("final_gate_report", "out/final_gate.json", read=[pareto_chair, hybrid_builder, leak_auditor], format="json")

scratch_a = Slot("scratch_a", "notes_track_a.md", write=[synth_spectral], read=[pareto_chair, hybrid_builder], blind_hidden=True, format="markdown")
scratch_b = Slot("scratch_b", "notes_track_b.md", write=[synth_analytic], read=[pareto_chair, hybrid_builder], blind_hidden=True, format="markdown")

# 3. Deterministic Chronological Zero-Leakage Evaluation Gates
gate_a = Gate(
    "gate_recsys_track_a",
    cmd="python3 eval_gate.py --candidate candidate_a_spectral_ease.py --output out/gate_a.json --min-ndcg10 0.14",
    cwd=".",
    output_slot=gate_a_rep,
    timeout_sec=180,
)
gate_b = Gate(
    "gate_recsys_track_b",
    cmd="python3 eval_gate.py --candidate candidate_b_symbolic_ranker.py --output out/gate_b.json --min-ndcg10 0.14",
    cwd=".",
    output_slot=gate_b_rep,
    timeout_sec=180,
)
final_recsys_gate = Gate(
    "gate_recsys_final",
    cmd="python3 eval_gate.py --candidate final_solution.py --output out/final_gate.json --min-ndcg10 0.16",
    cwd=".",
    output_slot=final_rep,
    timeout_sec=180,
)

# 4. Anti-Anchoring Workflow
workflow = Loop(
    name="recsys_code_synthesis_cycle",
    max_rounds=3,
    human_gate=["READY_TO_SHIP", "KILL"],
    stop_on=["READY_TO_SHIP", "KILL"],
    steps=[
        Parallel(
            synth_spectral.handoff(reads=[task_spec], must_modify=[cand_a, scratch_a]),
            synth_analytic.handoff(reads=[task_spec], must_modify=[cand_b, scratch_b]),
        ),
        Parallel(
            gate_a.check(),
            gate_b.check(),
        ),
        Parallel(
            pareto_judge.tournament_judge(reads=[task_spec, cand_a, cand_b, gate_a_rep, gate_b_rep]),
            leak_auditor.blind_review(reads=[task_spec, cand_a, cand_b, gate_a_rep, gate_b_rep]),
        ),
        pareto_chair.verdict(
            reads=[task_spec, cand_a, cand_b, gate_a_rep, gate_b_rep, scratch_a, scratch_b, final_sol, final_rep, "decisions"]
        ),
        hybrid_builder.evidence_rebuttal(
            reads=[task_spec, cand_a, cand_b, gate_a_rep, gate_b_rep, scratch_a, scratch_b, final_sol, final_rep, "decisions"],
            must_modify=[final_sol],
        ),
        final_recsys_gate.check(),
    ],
)
