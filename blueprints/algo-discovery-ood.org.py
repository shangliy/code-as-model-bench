"""Reusable Online Bandit & OOD Symbolic Physics Discovery Team (`algo-discovery-ood`) in persona-org v0.3.0 OrgDSL.

Targets regimes where static black-box ML (GBDT / MLP) structurally struggles:
  - Online Contextual Bandits under non-stationary drift (cumulative Regret + us/step update; zero stored static weights)
  - Out-of-Distribution (OOD) Symbolic Physics / ODE Extrapolation (train on low regime, evaluate on 2x-5x unseen high regime)

Architecture (6 zero-copy persona-pool roles + 3 deterministic Gates + 3 Parallel stages):
  1. `ml_synth_analytic` (`synth_analytic`) : Track A — Symbolic/ODE/conservation-law or domain-structured causal estimator (`candidate_a_symbolic.py`).
  2. `ml_synth_compact`  (`synth_spectral`) : Track B — Closed-form online matrix update (discounted LinUCB / RLS / sparse basis) (`candidate_b_closedform.py`).
  3. `ml_pareto_judge`   (`pareto_judge`)   : Cold-start blind TOURNAMENT_JUDGE scoring OOD NRMSE/R^2 or Regret x AST Complexity x Latency.
  4. `rev_code`          (`leak_auditor`)   : Cold-start blind forensic critic auditing causal step isolation, OOD split integrity, and polynomial memorization.
  5. `ml_pareto_chair`   (`pareto_chair`)   : Chief Algorithm-Discovery Chair triaging tournament & audit findings into final synthesis plans.
  6. `auto_researcher`   (`hybrid_builder`) : Fact-locked integrator executing EVIDENCE_REBUTTAL to emit `final_discovery.py` verified by `gate_ood_final`.
"""

project = Project(
    "Online Bandit & OOD Symbolic Physics Studio: Discover Compact Algorithms That Adapt Online and Extrapolate Out-of-Distribution",
    project_id="algo-discovery-ood",
    name="Online Bandit & OOD Symbolic Studio (Symbolic vs. Closed-Form Online Synthesis + Blind OOD/Regret Audit)",
    domain="online-and-ood-algorithm-discovery",
    team="algo-discovery-ood",
    budget_usd=20.0,
    max_per_run_usd=2.0,
    max_iterations=24,
    acceptance_criteria=[
        "Zero external ML/DL libraries and zero file/network I/O inside candidate artifacts (AST-verified).",
        "Online Bandit mode: strictly causal `select_arm(context) -> update(arm, reward)` API beating Epsilon-Greedy and vanilla LinUCB on cumulative regret under non-stationary drift with microsecond update latency.",
        "OOD Symbolic Physics mode: trained strictly on the in-distribution low regime and decisively outperforming HistGradientBoosting (GBDT) and MLP on the held-out unseen high-regime OOD split with low AST expression complexity.",
        "Explicitly reports runtime state RAM, per-step latency, and both in-distribution and OOD metrics (zero hidden lookahead).",
        "Both cold blind critics (`pareto_judge` via TOURNAMENT_JUDGE and `leak_auditor` via BLIND_REVIEW) sign off with 0 P0 leakage, lookahead, or Goodhart defects.",
    ],
    tags={"domain": "scientific-ml-and-bandits", "task": "ood-symbolic-and-online-bandits", "paradigm": "algorithm-discovery"},
)

# 1. Zero-copy recruitment of 6 calibrated global persona-pool experts
synth_symbolic = Person.use(
    "ml_synth_analytic",
    Persona.synth_analytic,
    name="Dr. Inductive Bias (Symbolic Physics & Structured Policy Synthesizer)",
    role_type="builder",
    write=True,
    skills=["algo-discovery-bench", "code-as-model-ml", "verified-engineering-loop", "scientific-eval-forensics"],
    objective="discover_parsimonious_ood_extrapolating_equations_or_policies",
    error_aversion="prefer_dimensional_consistency_and_parsimony_over_high_degree_polynomials",
    mission="Synthesize a parsimonious pure-NumPy symbolic/ODE discovery solver or structured contextual bandit policy in candidate_a_symbolic.py strictly on in-distribution/dev data; record mathematical derivations in private scratchpad.",
)

synth_online = Person.use(
    "ml_synth_compact",
    Persona.synth_spectral,
    name="Dr. Compact Spectral (Closed-Form Online & Sparse-Basis Synthesizer)",
    role_type="builder",
    write=True,
    skills=["algo-discovery-bench", "code-as-model-ml", "verified-engineering-loop", "scientific-eval-forensics"],
    objective="minimize_regret_and_ood_error_with_closed_form_algebra",
    error_aversion="prefer_exact_sherman_morrison_and_sparse_basis_over_brittle_heuristics",
    mission="Synthesize a compact closed-form solver in candidate_b_closedform.py using discounted Sherman-Morrison RLS / LinUCB / Thompson updates or sparse SINDy-style basis pursuit strictly on in-distribution/dev data.",
)

pareto_judge = Person.use(
    "ml_pareto_judge",
    Persona.pareto_judge,
    name="Dr. Pareto Referee (Cold Blind OOD & Regret Tournament Judge)",
    role_type="referee",
    blind=True,
    distinct_from=[synth_symbolic, synth_online],
    validators=["evidence_anchor_required"],
    skills=["algo-discovery-bench", "code-as-model-ml", "scientific-eval-forensics"],
    objective="select_or_synthesize_parsimonious_ood_and_regret_winner",
    error_aversion="prefer_false_positive_over_missed_flaw",
    mission="Compare anonymized Track A and Track B source code and deterministic gate JSONs cold on OOD R^2/NRMSE (or non-stationary cumulative regret), AST expression complexity / code bytes, and per-step latency vs. GBDT/MLP/LinUCB baselines.",
)

leak_auditor = Person.use(
    "rev_code",
    Persona.blind_reviewer,
    name="Dr. Cold-Audit Blind Code Reviewer",
    role_type="referee",
    blind=True,
    distinct_from=[synth_symbolic, synth_online],
    validators=["evidence_anchor_required"],
    skills=["code-and-security-audit", "scientific-eval-forensics"],
    objective="detect_causal_lookahead_ood_leakage_and_numerical_instability",
    error_aversion="prefer_false_positive_over_missed_flaw",
    mission="Audit candidate source code and gate reports cold for future-reward peeking, hardcoded ground-truth equation constants leaked from test splits, exploding OOD divergences, or non-deterministic PRNG bugs.",
)

pareto_chair = Person.use(
    "ml_pareto_chair",
    Persona.pareto_chair,
    name="Prof. ML Systems Chair (OOD & Online Discovery Lead)",
    role_type="advisor",
    distinct_from=[synth_symbolic, synth_online],
    skills=["algo-discovery-bench", "code-as-model-ml", "scientific-eval-forensics", "spec-and-architecture-design"],
    verdicts=["REVISION_PLAN", "HYBRID_PLAN", "READY_TO_SHIP", "KILL"],
    mission="Synthesize cold tournament verdicts, forensic audit findings, deterministic gate JSONs, and builder scratchpads into surgical revision or hybrid synthesis plans; withhold READY_TO_SHIP until OOD/Regret superiority and causal integrity hold.",
)

hybrid_builder = Person.use(
    "auto_researcher",
    Persona.phd_student,
    name="Dr. AutoResearch (Fact-Locked Discovery Integrator)",
    role_type="builder",
    write=True,
    skills=["algo-discovery-bench", "code-as-model-ml", "verified-engineering-loop", "scientific-eval-forensics"],
    mission="Execute the Chair's finalization plan in final_discovery.py with verified causal/OOD isolation, parsimonious structure, and clean deterministic gate passage.",
)

# 2. Isolated Blackboard Slots
task_spec = Slot("task_spec", "SPEC.md", write=[pareto_chair], read=[synth_symbolic, synth_online, pareto_judge, leak_auditor, pareto_chair, hybrid_builder], format="markdown")
cand_a = Slot("cand_a", "candidate_a_symbolic.py", write=[synth_symbolic], read=[pareto_judge, leak_auditor, pareto_chair, hybrid_builder], format="text")
cand_b = Slot("cand_b", "candidate_b_closedform.py", write=[synth_online], read=[pareto_judge, leak_auditor, pareto_chair, hybrid_builder], format="text")
gate_a_rep = Slot("gate_a_report", "out/gate_a.json", read=[pareto_judge, leak_auditor, pareto_chair, hybrid_builder], format="json")
gate_b_rep = Slot("gate_b_report", "out/gate_b.json", read=[pareto_judge, leak_auditor, pareto_chair, hybrid_builder], format="json")
final_sol = Slot("final_discovery", "final_discovery.py", write=[hybrid_builder], read=[pareto_chair, hybrid_builder, leak_auditor], format="text")
final_rep = Slot("final_gate_report", "out/final_gate.json", read=[pareto_chair, hybrid_builder, leak_auditor], format="json")

scratch_a = Slot("scratch_a", "notes_track_a.md", write=[synth_symbolic], read=[pareto_chair, hybrid_builder], blind_hidden=True, format="markdown")
scratch_b = Slot("scratch_b", "notes_track_b.md", write=[synth_online], read=[pareto_chair, hybrid_builder], blind_hidden=True, format="markdown")

# 3. Deterministic OOD / Causal Regret Gates
gate_a = Gate(
    "gate_ood_track_a",
    cmd="python3 eval_gate.py --candidate candidate_a_symbolic.py --output out/gate_a.json",
    cwd=".",
    output_slot=gate_a_rep,
    timeout_sec=180,
)
gate_b = Gate(
    "gate_ood_track_b",
    cmd="python3 eval_gate.py --candidate candidate_b_closedform.py --output out/gate_b.json",
    cwd=".",
    output_slot=gate_b_rep,
    timeout_sec=180,
)
gate_final = Gate(
    "gate_ood_final",
    cmd="python3 eval_gate.py --candidate final_discovery.py --output out/final_gate.json",
    cwd=".",
    output_slot=final_rep,
    timeout_sec=180,
)

# 4. Anti-Anchoring Dual-Track Workflow
workflow = Loop(
    name="algo_discovery_ood_cycle",
    max_rounds=3,
    human_gate=["READY_TO_SHIP", "KILL"],
    stop_on=["READY_TO_SHIP", "KILL"],
    steps=[
        Parallel(
            synth_symbolic.handoff(reads=[task_spec], must_modify=[cand_a, scratch_a]),
            synth_online.handoff(reads=[task_spec], must_modify=[cand_b, scratch_b]),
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
        gate_final.check(),
    ],
)
