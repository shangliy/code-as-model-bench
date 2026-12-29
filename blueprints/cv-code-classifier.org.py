"""Reusable Computer Vision Code-as-Model Team (`cv-code-classifier`) in persona-org v0.3.0 OrgDSL.

Inspired by late-2026 LLM Code-Synthesis ML breakthroughs (Miles Cranmer's 154B spectral-ASCII MNIST
classifier, Joe Philleo's sub-KB Codex classifier, and MSR/UCB multi-agent search). Verified across
MNIST (28x28), Fashion-MNIST (28x28 textures), and CIFAR-10 (32x32x3 RGB natural images).

Architecture (6 zero-copy persona-pool roles + 3 deterministic Gates + 3 Parallel stages):
  1. `ml_synth_compact`  (`synth_spectral`) : Track A — Ultra-compact spectral-curvature / 4-bit nibble code-golf classifier.
  2. `ml_synth_analytic` (`synth_analytic`) : Track B — High-accuracy pure-NumPy feature program (HOG, Opponent-Color, zero-byte random conv & RFF + closed-form Ridge).
  3. `ml_pareto_judge`   (`pareto_judge`)   : Cold-start blind TOURNAMENT_JUDGE scoring Track A vs Track B on Accuracy x Bytes x Latency Pareto frontier.
  4. `rev_code`          (`leak_auditor`)   : Cold-start blind forensic critic auditing AST imports, test-split zero-leakage, determinism, and class-recall collapse.
  5. `ml_pareto_chair`   (`pareto_chair`)   : Chief ML Scientist triaging blind tournament & audit findings into surgical next-round or hybrid-merge plans.
  6. `auto_researcher`   (`hybrid_builder`) : Fact-locked integrator executing EVIDENCE_REBUTTAL to synthesize `final_solution.py` verified by `gate_cv_final`.
"""

project = Project(
    "Computer Vision Code-as-Model Studio: Synthesize Self-Contained Pure-NumPy Vision Classifiers on the Accuracy x Bytes x Latency Pareto Frontier",
    project_id="cv-code-classifier",
    name="CV Code-as-Model Studio (Dual-Track Parallel Synthesis + Blind Pareto Tournament + Deterministic Eval Gates)",
    domain="ml-cv-code-synthesis",
    team="cv-code-classifier",
    budget_usd=25.0,
    max_per_run_usd=2.5,
    max_iterations=24,
    acceptance_criteria=[
        "Zero external ML frameworks (no torch/sklearn/tensorflow) and zero external checkpoint files inside inference artifacts (AST-verified).",
        "Strict zero-leakage split: all feature search, quantization, and closed-form fitting run strictly on train + val; official test set is untouched until deterministic Gate execution.",
        "Track A delivers an ultra-compact spectral/packed classifier dominating raw-pixel baselines on bytes-per-accuracy.",
        "Track B / Hybrid Winner delivers a compact self-contained pure-NumPy classifier decisively beating raw-pixel linear baselines with deterministic reproducibility.",
        "Both cold blind critics (`pareto_judge` via TOURNAMENT_JUDGE and `leak_auditor` via BLIND_REVIEW) sign off with 0 P0 leakage or Goodhart defects.",
    ],
    tags={"domain": "traditional-ml", "task": "computer-vision", "paradigm": "code-as-model"},
)

# 1. Zero-copy recruitment of 6 calibrated global persona-pool experts
synth_spectral = Person.use(
    "ml_synth_compact",
    Persona.synth_spectral,
    name="Dr. Compact Spectral (Ultra-Compact & Closed-Form ML Synthesizer)",
    role_type="builder",
    write=True,
    skills=["code-as-model-ml", "verified-engineering-loop", "scientific-eval-forensics"],
    objective="minimize_code_and_weight_bytes_at_high_accuracy",
    error_aversion="prefer_mathematical_compactness_over_brute_force_parameters",
    mission="Synthesize an ultra-compact pure-NumPy vision classifier using spectral-curvature transforms and 4-bit nibble or ASCII-overflow weight encodings; fit strictly on train/val splits and record math rationale in private scratchpad.",
)

synth_analytic = Person.use(
    "ml_synth_analytic",
    Persona.synth_analytic,
    name="Dr. Inductive Bias (Interpretable Feature & Symbolic ML Synthesizer)",
    role_type="builder",
    write=True,
    skills=["code-as-model-ml", "verified-engineering-loop", "scientific-eval-forensics"],
    objective="maximize_heldout_accuracy_without_neural_backprop",
    error_aversion="prefer_explicit_geometric_invariance_over_opaque_overfitting",
    mission="Synthesize a compact pure-NumPy computer vision feature program (domain-appropriate deskewing or opponent-color pyramids, multi-scale HOG, zero-byte-seed random receptive fields and RFF, closed-form Ridge) strictly on train/val splits.",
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
    objective="select_or_synthesize_pareto_optimal_code_classifier",
    error_aversion="prefer_false_positive_over_missed_flaw",
    mission="Compare anonymized Track A and Track B classifier source code and deterministic gate metrics cold on Accuracy, 95% CI, core byte size, CPU latency, and worst-class recall; issue SELECT_A, SELECT_B, SYNTHESIZE_HYBRID, or REJECT_BOTH anchored to exact metric lines.",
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
    objective="detect_data_leakage_cheating_and_numerical_bugs",
    error_aversion="prefer_false_positive_over_missed_flaw",
    mission="Audit candidate CV code and gate reports cold for test-set leakage, hidden external dependencies, non-determinism, val-vs-test overfitting gaps, integer overflow collapse, or silent fallback bugs.",
)

pareto_chair = Person.use(
    "ml_pareto_chair",
    Persona.pareto_chair,
    name="Prof. ML Systems Chair (Pareto Synthesis & Triage Lead)",
    role_type="advisor",
    distinct_from=[synth_spectral, synth_analytic],
    skills=["code-as-model-ml", "scientific-eval-forensics", "spec-and-architecture-design"],
    verdicts=["REVISION_PLAN", "HYBRID_PLAN", "READY_TO_SHIP", "KILL"],
    mission="Synthesize cold tournament verdicts, leakage audit findings, deterministic gate JSONs, and builder scratchpads into surgical next-round fixes or a concrete hybrid fusion specification; withhold READY_TO_SHIP until all acceptance criteria hold.",
)

hybrid_builder = Person.use(
    "auto_researcher",
    Persona.phd_student,
    name="Dr. AutoResearch (Fact-Locked Hybrid Integrator)",
    role_type="builder",
    write=True,
    skills=["code-as-model-ml", "verified-engineering-loop", "scientific-eval-forensics"],
    mission="Execute the Chair's hybrid fusion or revision plan in final_solution.py with zero test-set contamination, verified quantization fidelity, and clean deterministic gate passage.",
)

# 2. Isolated Blackboard Slots
task_spec = Slot("task_spec", "SPEC.md", write=[pareto_chair], read=[synth_spectral, synth_analytic, pareto_judge, leak_auditor, pareto_chair, hybrid_builder], format="markdown")
cand_a = Slot("cand_a", "candidate_a_spectral.py", write=[synth_spectral], read=[pareto_judge, leak_auditor, pareto_chair, hybrid_builder], format="text")
cand_b = Slot("cand_b", "candidate_b_compact_ml.py", write=[synth_analytic], read=[pareto_judge, leak_auditor, pareto_chair, hybrid_builder], format="text")
gate_a_rep = Slot("gate_a_report", "out/gate_a.json", read=[pareto_judge, leak_auditor, pareto_chair, hybrid_builder], format="json")
gate_b_rep = Slot("gate_b_report", "out/gate_b.json", read=[pareto_judge, leak_auditor, pareto_chair, hybrid_builder], format="json")
final_sol = Slot("final_solution", "final_solution.py", write=[hybrid_builder], read=[pareto_chair, hybrid_builder, leak_auditor], format="text")
final_rep = Slot("final_gate_report", "out/final_gate.json", read=[pareto_chair, hybrid_builder, leak_auditor], format="json")

scratch_a = Slot("scratch_a", "notes_track_a.md", write=[synth_spectral], read=[pareto_chair, hybrid_builder], blind_hidden=True, format="markdown")
scratch_b = Slot("scratch_b", "notes_track_b.md", write=[synth_analytic], read=[pareto_chair, hybrid_builder], blind_hidden=True, format="markdown")

# 3. Deterministic Execution & Anti-Leakage Gates
gate_a = Gate(
    "gate_cv_track_a",
    cmd="python3 eval_gate.py --candidate candidate_a_spectral.py --output out/gate_a.json --min-acc 0.90",
    cwd=".",
    output_slot=gate_a_rep,
    timeout_sec=180,
)
gate_b = Gate(
    "gate_cv_track_b",
    cmd="python3 eval_gate.py --candidate candidate_b_compact_ml.py --output out/gate_b.json --min-acc 0.95",
    cwd=".",
    output_slot=gate_b_rep,
    timeout_sec=180,
)
final_cv_gate = Gate(
    "gate_cv_final",
    cmd="python3 eval_gate.py --candidate final_solution.py --output out/final_gate.json --min-acc 0.97",
    cwd=".",
    output_slot=final_rep,
    timeout_sec=180,
)

# 4. Anti-Anchoring Workflow
workflow = Loop(
    name="cv_code_synthesis_cycle",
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
        final_cv_gate.check(),
    ],
)
