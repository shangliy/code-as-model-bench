"""Reusable Edge Signal & Bare-Metal C99/WASM Discovery Team (`edge-signal-c99`) in persona-org v0.3.0 OrgDSL.

Targets the 3D Pareto frontier (Accuracy/F1 x Exact Bytes x Microsecond Latency) on edge biomedical
and industrial DSP tasks (MIT-BIH ECG arrhythmia, CWRU bearing vibration, low-power KWS) — reversing
the Python/NumPy CPU latency trap by compiling standalone zero-malloc ANSI C99 (`<16 KB`) artifacts
that beat scikit-learn on BOTH footprint AND inference speed.

Architecture (6 zero-copy persona-pool roles + 3 deterministic Compiler/UBSan/Eval Gates + 3 Parallel stages):
  1. `ml_synth_compact` (`synth_spectral`) : Track A — Pure-NumPy spectral/wavelet reference classifier (`candidate_a_spectral.py`).
  2. `edge_c99_eng`     (`synth_edge_c99`) : Track B — Single-file zero-malloc ANSI C99 DSP + quantized inference (`candidate_b_edge.c`).
  3. `ml_pareto_judge`  (`pareto_judge`)   : Cold-start blind TOURNAMENT_JUDGE scoring Macro-F1 x Source/Object Bytes x us/sample vs. sklearn.
  4. `rev_code`         (`leak_auditor`)   : Cold-start blind forensic critic auditing patient/subject-disjoint splits, UBSan/ASan, symbols, and parity.
  5. `ml_pareto_chair`  (`pareto_chair`)   : Chief Edge-ML Chair triaging 3D Pareto findings into surgical DSP/C99 fusion plans.
  6. `auto_researcher`  (`hybrid_builder`) : Fact-locked integrator executing EVIDENCE_REBUTTAL to emit `final_edge.c` verified by `gate_edge_final`.
"""

project = Project(
    "Edge Signal & C99/WASM 3D-Pareto Studio: Synthesize Auditable <16KB Zero-Malloc ANSI C99 Biomedical & Industrial DSP Models Faster Than sklearn",
    project_id="edge-signal-c99",
    name="Edge Signal C99/WASM Studio (Python Spectral Reference + Bare-Metal C99 Compilation + UBSan & 3D Pareto Gates)",
    domain="edge-dsp-c99-synthesis",
    team="edge-signal-c99",
    budget_usd=25.0,
    max_per_run_usd=2.5,
    max_iterations=24,
    acceptance_criteria=[
        "Strict subject/record-disjoint held-out split (e.g., MIT-BIH DS1 train vs. DS2 unseen patients; unseen RPM/load for bearing vibration).",
        "Track B / Final C99 artifact compiles cleanly with `gcc -O3 -std=c99 -Wall -Wextra -Werror`, passes `-fsanitize=undefined,address` smoke check, and allocates zero heap memory on the hot path.",
        "Final C99 artifact is <= 16 KB self-contained source with zero external file/network libc symbols and matches Python reference predictions within <= 1e-5.",
        "Beats local scikit-learn baselines on BOTH footprint AND CPU inference latency (microseconds/sample), closing the Python/NumPy latency gap.",
        "Both cold blind critics (`pareto_judge` via TOURNAMENT_JUDGE and `leak_auditor` via BLIND_REVIEW) sign off with 0 P0 leakage, UB, or worst-class recall defects.",
    ],
    tags={"domain": "edge-tinyml", "task": "ecg-vibration-dsp", "paradigm": "c99-artifact-as-code"},
)

# 1. Zero-copy recruitment of 6 calibrated global persona-pool experts
synth_spectral = Person.use(
    "ml_synth_compact",
    Persona.synth_spectral,
    name="Dr. Compact Spectral (Pure-NumPy DSP & Spectral Reference Synthesizer)",
    role_type="builder",
    write=True,
    skills=["algo-discovery-bench", "code-as-model-ml", "verified-engineering-loop", "scientific-eval-forensics"],
    objective="maximize_subject_disjoint_f1_with_compact_dsp_features",
    error_aversion="prefer_clean_low_dim_spectral_morphology_over_heavy_filterbanks",
    mission="Synthesize a clean pure-NumPy spectral/morphological reference classifier in candidate_a_spectral.py (Goertzel/FFT bands, peak morphology, RR/envelope stats + quantized Ridge/linear readout) fit strictly on train/val subjects.",
)

synth_edge_c99 = Person.use(
    "edge_c99_eng",
    Persona.synth_edge_c99,
    name="Dr. Baremetal C99 (Zero-Dependency C99/WASM Edge DSP & Inference Compiler)",
    role_type="builder",
    write=True,
    skills=["algo-discovery-bench", "code-as-model-ml", "verified-engineering-loop", "scientific-eval-forensics"],
    objective="beat_sklearn_on_both_footprint_and_microsecond_latency_in_c99",
    error_aversion="prefer_zero_malloc_ubsan_clean_c99_over_unsafe_micro_optimizations",
    mission="Synthesize a single-file, zero-dependency ANSI C99 edge model in candidate_b_edge.c exposing `int predict(const float *x, int n)` with stack-only DSP, int4/int8 quantized weights, `-Werror` + UBSan cleanliness, and <16 KB source.",
)

pareto_judge = Person.use(
    "ml_pareto_judge",
    Persona.pareto_judge,
    name="Dr. Pareto Referee (Cold Blind 3D-Pareto Tournament Judge)",
    role_type="referee",
    blind=True,
    distinct_from=[synth_spectral, synth_edge_c99],
    validators=["evidence_anchor_required"],
    skills=["algo-discovery-bench", "code-as-model-ml", "scientific-eval-forensics"],
    objective="evaluate_3d_pareto_metric_bytes_and_latency",
    error_aversion="prefer_false_positive_over_missed_flaw",
    mission="Compare anonymized Track A (Python spectral) and Track B (ANSI C99) code and deterministic gate JSONs cold on Macro-F1, worst-class recall (e.g., rare arrhythmia/fault classes), exact source & .o bytes, and microseconds/sample latency vs. sklearn.",
)

leak_auditor = Person.use(
    "rev_code",
    Persona.blind_reviewer,
    name="Dr. Cold-Audit Blind Code & C99 Safety Referee",
    role_type="referee",
    blind=True,
    distinct_from=[synth_spectral, synth_edge_c99],
    validators=["evidence_anchor_required"],
    skills=["code-and-security-audit", "scientific-eval-forensics"],
    objective="detect_patient_leakage_c99_ub_and_forbidden_symbols",
    error_aversion="prefer_false_positive_over_missed_flaw",
    mission="Audit candidate Python/C99 source code and compiler/UBSan gate outputs cold for subject-split leakage, buffer overruns, signed overflow, heap allocations, forbidden libc I/O symbols, or numerical drift.",
)

pareto_chair = Person.use(
    "ml_pareto_chair",
    Persona.pareto_chair,
    name="Prof. ML Systems Chair (Edge 3D-Pareto Triage Lead)",
    role_type="advisor",
    distinct_from=[synth_spectral, synth_edge_c99],
    skills=["algo-discovery-bench", "code-as-model-ml", "scientific-eval-forensics", "spec-and-architecture-design"],
    verdicts=["REVISION_PLAN", "HYBRID_PLAN", "READY_TO_SHIP", "KILL"],
    mission="Synthesize cold 3D-Pareto verdicts, C99 safety audit findings, deterministic gate JSONs, and builder scratchpads into surgical DSP/C99 fusion plans; withhold READY_TO_SHIP until F1, <16 KB size, UBSan clean, and >10x latency advantage over sklearn hold.",
)

hybrid_builder = Person.use(
    "auto_researcher",
    Persona.phd_student,
    name="Dr. AutoResearch (Fact-Locked C99 Final Integrator)",
    role_type="builder",
    write=True,
    skills=["algo-discovery-bench", "code-as-model-ml", "verified-engineering-loop", "scientific-eval-forensics"],
    mission="Execute the Chair's finalization plan in final_edge.c combining the strongest DSP features with clean zero-malloc C99 compilation, UBSan passage, and verified Python parity.",
)

# 2. Isolated Blackboard Slots
task_spec = Slot("task_spec", "SPEC.md", write=[pareto_chair], read=[synth_spectral, synth_edge_c99, pareto_judge, leak_auditor, pareto_chair, hybrid_builder], format="markdown")
cand_a = Slot("cand_a", "candidate_a_spectral.py", write=[synth_spectral], read=[pareto_judge, leak_auditor, pareto_chair, hybrid_builder], format="text")
cand_b = Slot("cand_b", "candidate_b_edge.c", write=[synth_edge_c99], read=[pareto_judge, leak_auditor, pareto_chair, hybrid_builder], format="text")
gate_a_rep = Slot("gate_a_report", "out/gate_a.json", read=[pareto_judge, leak_auditor, pareto_chair, hybrid_builder], format="json")
gate_b_rep = Slot("gate_b_report", "out/gate_b.json", read=[pareto_judge, leak_auditor, pareto_chair, hybrid_builder], format="json")
final_sol = Slot("final_edge", "final_edge.c", write=[hybrid_builder], read=[pareto_chair, hybrid_builder, leak_auditor], format="text")
final_rep = Slot("final_gate_report", "out/final_gate.json", read=[pareto_chair, hybrid_builder, leak_auditor], format="json")

scratch_a = Slot("scratch_a", "notes_track_a.md", write=[synth_spectral], read=[pareto_chair, hybrid_builder], blind_hidden=True, format="markdown")
scratch_b = Slot("scratch_b", "notes_track_b.md", write=[synth_edge_c99], read=[pareto_chair, hybrid_builder], blind_hidden=True, format="markdown")

# 3. Deterministic Compiler + UBSan + Subject-Disjoint Eval Gates
gate_a = Gate(
    "gate_edge_track_a",
    cmd="python3 eval_gate.py --candidate candidate_a_spectral.py --output out/gate_a.json",
    cwd=".",
    output_slot=gate_a_rep,
    timeout_sec=180,
)
gate_b = Gate(
    "gate_edge_track_b",
    cmd="python3 eval_gate.py --candidate candidate_b_edge.c --ubsan --output out/gate_b.json",
    cwd=".",
    output_slot=gate_b_rep,
    timeout_sec=180,
)
gate_final = Gate(
    "gate_edge_final",
    cmd="python3 eval_gate.py --candidate final_edge.c --ubsan --output out/final_gate.json",
    cwd=".",
    output_slot=final_rep,
    timeout_sec=180,
)

# 4. Anti-Anchoring Dual-Track Workflow
workflow = Loop(
    name="edge_signal_c99_cycle",
    max_rounds=3,
    human_gate=["READY_TO_SHIP", "KILL"],
    stop_on=["READY_TO_SHIP", "KILL"],
    steps=[
        Parallel(
            synth_spectral.handoff(reads=[task_spec], must_modify=[cand_a, scratch_a]),
            synth_edge_c99.handoff(reads=[task_spec], must_modify=[cand_b, scratch_b]),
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
