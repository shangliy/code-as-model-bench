"""Reusable Systems Heuristic Discovery Team (`sys-heuristic-bench`) in persona-org v0.3.0 OrgDSL.

Targets zero-weight Algorithm-as-Code benchmarks where heavy ML frameworks cannot sit on the hot path:
  - Cache Eviction Policies (Zipfian, scan-heavy, looping, phase-shift traces vs. LRU / LFU / ARC / S3-FIFO)
  - Online Bin Packing / Job Scheduling / Lossless Compression Predictors

Architecture (6 zero-copy persona-pool roles + 3 deterministic Gates + 3 Parallel stages):
  1. `sys_heuristic_eng` (`synth_systems`)  : Track A — Queue/ghost-list scan-resistant hot-path policy (`candidate_a_policy.py`).
  2. `ml_synth_compact`  (`synth_spectral`) : Track B — Frequency-sketch / time-decay analytic policy (`candidate_b_sketch.py`).
  3. `ml_pareto_judge`   (`pareto_judge`)   : Cold-start blind TOURNAMENT_JUDGE scoring Miss Ratio x Metadata Bytes x us/op across all workload families.
  4. `rev_code`          (`leak_auditor`)   : Cold-start blind forensic critic auditing AST purity, O(1) complexity, scan-collapse, and trace leakage.
  5. `ml_pareto_chair`   (`pareto_chair`)   : Chief Systems-ML Chair triaging tournament & audit findings into surgical revision or hybrid synthesis.
  6. `auto_researcher`   (`hybrid_builder`) : Fact-locked integrator executing EVIDENCE_REBUTTAL to produce `final_policy.py` verified by `gate_sys_final`.
"""

project = Project(
    "Systems Heuristic Discovery Studio: Synthesize Zero-Weight O(1) Cache Eviction & Scheduling Policies on Multi-Workload Traces",
    project_id="sys-heuristic-bench",
    name="Systems Heuristic Discovery Studio (Dual-Track Policy/Sketch Synthesis + Blind Pareto Tournament + Multi-Trace Gates)",
    domain="systems-algorithm-discovery",
    team="sys-heuristic-bench",
    budget_usd=20.0,
    max_per_run_usd=2.0,
    max_iterations=24,
    acceptance_criteria=[
        "Zero external ML frameworks, zero pre-trained weights, and zero file/network I/O inside policy artifacts (AST-verified).",
        "Amortized O(1) hot-path complexity with bounded per-entry metadata (<= 64 B/entry) and deterministic replay across seeds.",
        "Beats LRU, LFU, and FIFO on mean miss ratio across held-out unseen workload families (Zipfian, sequential scan, looping, phase-shift) without collapsing on scan traces.",
        "Explicitly reports runtime state RAM, microseconds/op latency, and worst-regime delta vs. S3-FIFO / ARC (zero misleading weight-compression claims).",
        "Both cold blind critics (`pareto_judge` via TOURNAMENT_JUDGE and `leak_auditor` via BLIND_REVIEW) sign off with 0 P0 complexity, scan-collapse, or trace-leakage defects.",
    ],
    tags={"domain": "ml-for-systems", "task": "cache-eviction-scheduling", "paradigm": "algorithm-as-code"},
)

# 1. Zero-copy recruitment of 6 calibrated global persona-pool experts
synth_systems = Person.use(
    "sys_heuristic_eng",
    Persona.synth_systems,
    name="Dr. Trace Policy (Systems Heuristic & Cache/Scheduling Algorithm Synthesizer)",
    role_type="builder",
    write=True,
    skills=["algo-discovery-bench", "verified-engineering-loop", "scientific-eval-forensics"],
    objective="minimize_multi_workload_miss_ratio_at_o1_latency",
    error_aversion="prefer_scan_resistant_bounded_metadata_over_brittle_trace_tuning",
    mission="Synthesize a zero-weight O(1) cache eviction or online scheduling policy in candidate_a_policy.py using ghost queues, small probation filters, and frequency aging; tune strictly on dev traces and document invariants in private scratchpad.",
)

synth_sketch = Person.use(
    "ml_synth_compact",
    Persona.synth_spectral,
    name="Dr. Compact Spectral (Sketch & Analytic Decay Policy Synthesizer)",
    role_type="builder",
    write=True,
    skills=["algo-discovery-bench", "code-as-model-ml", "verified-engineering-loop", "scientific-eval-forensics"],
    objective="synthesize_compact_analytic_frequency_recency_policy",
    error_aversion="prefer_mathematical_simplicity_and_tiny_state_over_heavy_heaps",
    mission="Synthesize an alternative ultra-compact analytic policy in candidate_b_sketch.py using Count-Min / TinyLFU-style sketches, exponential recency decay, or closed-form admission rules; tune strictly on dev traces.",
)

pareto_judge = Person.use(
    "ml_pareto_judge",
    Persona.pareto_judge,
    name="Dr. Pareto Referee (Cold Blind Systems-ML Tournament Judge)",
    role_type="referee",
    blind=True,
    distinct_from=[synth_systems, synth_sketch],
    validators=["evidence_anchor_required"],
    skills=["algo-discovery-bench", "code-as-model-ml", "scientific-eval-forensics"],
    objective="select_or_synthesize_pareto_optimal_systems_policy",
    error_aversion="prefer_false_positive_over_missed_flaw",
    mission="Compare anonymized Track A and Track B policy source code and deterministic multi-trace gate JSONs cold on mean miss ratio, worst-workload delta (especially scan/phase-shift), per-op latency (us/op), and metadata RAM; issue SELECT_A, SELECT_B, SYNTHESIZE_HYBRID, or REJECT_BOTH.",
)

leak_auditor = Person.use(
    "rev_code",
    Persona.blind_reviewer,
    name="Dr. Cold-Audit Blind Code Reviewer",
    role_type="referee",
    blind=True,
    distinct_from=[synth_systems, synth_sketch],
    validators=["evidence_anchor_required"],
    skills=["code-and-security-audit", "scientific-eval-forensics"],
    objective="detect_trace_leakage_hidden_on_loops_and_unbounded_memory",
    error_aversion="prefer_false_positive_over_missed_flaw",
    mission="Audit candidate policy source code and gate reports cold for hidden O(n) scans inside evict(), unbounded ghost-queue memory growth, trace lookahead/leakage, forbidden imports, or non-determinism.",
)

pareto_chair = Person.use(
    "ml_pareto_chair",
    Persona.pareto_chair,
    name="Prof. ML Systems Chair (Algorithm Discovery & Triage Lead)",
    role_type="advisor",
    distinct_from=[synth_systems, synth_sketch],
    skills=["algo-discovery-bench", "code-as-model-ml", "scientific-eval-forensics", "spec-and-architecture-design"],
    verdicts=["REVISION_PLAN", "HYBRID_PLAN", "READY_TO_SHIP", "KILL"],
    mission="Synthesize cold tournament verdicts, forensic audit findings, multi-trace gate JSONs, and builder scratchpads into surgical next-round fixes or a clean hybrid policy spec; withhold READY_TO_SHIP until all workload families and O(1)/RAM constraints pass.",
)

hybrid_builder = Person.use(
    "auto_researcher",
    Persona.phd_student,
    name="Dr. AutoResearch (Fact-Locked Hybrid Policy Integrator)",
    role_type="builder",
    write=True,
    skills=["algo-discovery-bench", "verified-engineering-loop", "scientific-eval-forensics"],
    mission="Execute the Chair's hybrid fusion or revision plan in final_policy.py with verified O(1) hot path, bounded metadata, zero trace contamination, and clean multi-trace gate passage.",
)

# 2. Isolated Blackboard Slots
task_spec = Slot("task_spec", "SPEC.md", write=[pareto_chair], read=[synth_systems, synth_sketch, pareto_judge, leak_auditor, pareto_chair, hybrid_builder], format="markdown")
cand_a = Slot("cand_a", "candidate_a_policy.py", write=[synth_systems], read=[pareto_judge, leak_auditor, pareto_chair, hybrid_builder], format="text")
cand_b = Slot("cand_b", "candidate_b_sketch.py", write=[synth_sketch], read=[pareto_judge, leak_auditor, pareto_chair, hybrid_builder], format="text")
gate_a_rep = Slot("gate_a_report", "out/gate_a.json", read=[pareto_judge, leak_auditor, pareto_chair, hybrid_builder], format="json")
gate_b_rep = Slot("gate_b_report", "out/gate_b.json", read=[pareto_judge, leak_auditor, pareto_chair, hybrid_builder], format="json")
final_sol = Slot("final_policy", "final_policy.py", write=[hybrid_builder], read=[pareto_chair, hybrid_builder, leak_auditor], format="text")
final_rep = Slot("final_gate_report", "out/final_gate.json", read=[pareto_chair, hybrid_builder, leak_auditor], format="json")

scratch_a = Slot("scratch_a", "notes_track_a.md", write=[synth_systems], read=[pareto_chair, hybrid_builder], blind_hidden=True, format="markdown")
scratch_b = Slot("scratch_b", "notes_track_b.md", write=[synth_sketch], read=[pareto_chair, hybrid_builder], blind_hidden=True, format="markdown")

# 3. Deterministic Multi-Workload Trace Gates
gate_a = Gate(
    "gate_sys_track_a",
    cmd="python3 eval_gate.py --candidate candidate_a_policy.py --output out/gate_a.json",
    cwd=".",
    output_slot=gate_a_rep,
    timeout_sec=180,
)
gate_b = Gate(
    "gate_sys_track_b",
    cmd="python3 eval_gate.py --candidate candidate_b_sketch.py --output out/gate_b.json",
    cwd=".",
    output_slot=gate_b_rep,
    timeout_sec=180,
)
gate_final = Gate(
    "gate_sys_final",
    cmd="python3 eval_gate.py --candidate final_policy.py --output out/final_gate.json",
    cwd=".",
    output_slot=final_rep,
    timeout_sec=180,
)

# 4. Anti-Anchoring Dual-Track Workflow
workflow = Loop(
    name="sys_heuristic_discovery_cycle",
    max_rounds=3,
    human_gate=["READY_TO_SHIP", "KILL"],
    stop_on=["READY_TO_SHIP", "KILL"],
    steps=[
        Parallel(
            synth_systems.handoff(reads=[task_spec], must_modify=[cand_a, scratch_a]),
            synth_sketch.handoff(reads=[task_spec], must_modify=[cand_b, scratch_b]),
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
