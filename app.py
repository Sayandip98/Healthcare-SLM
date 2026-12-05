"""Offline On-Premise Healthcare SLM — Streamlit Clinical Documentation Assistant."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import pandas as pd
import streamlit as st

from src.safety.refusal_handler import CLINICIAN_DISCLAIMER
from src.utils.config import load_yaml
from src.utils.hardware import get_hardware_info


st.set_page_config(
    page_title="Healthcare SLM — Clinical Documentation Assistant",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Professional blue-and-white hospital UI theme
st.markdown(
    """
    <style>
    .stApp { background-color: #F7FAFC; color: #1A202C; }
    [data-testid="stSidebar"] { background-color: #0F3D6E; color: #FFFFFF; }
    [data-testid="stSidebar"] * { color: #FFFFFF !important; }
    .hospital-banner {
        background: linear-gradient(90deg, #0D47A1 0%, #1976D2 100%);
        color: #FFFFFF;
        padding: 1.1rem 1.4rem;
        border-radius: 10px;
        margin-bottom: 1rem;
    }
    .disclaimer-box {
        background-color: #EBF8FF;
        border-left: 5px solid #1976D2;
        padding: 0.75rem 1rem;
        border-radius: 6px;
        color: #1A365D;
        font-size: 0.92rem;
        margin-top: 0.75rem;
    }
    .safety-fail {
        background-color: #FFF5F5;
        border-left: 5px solid #C53030;
        padding: 0.75rem 1rem;
        border-radius: 6px;
        color: #742A2A;
    }
    .safety-pass {
        background-color: #F0FFF4;
        border-left: 5px solid #2F855A;
        padding: 0.75rem 1rem;
        border-radius: 6px;
        color: #22543D;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading quantized on-premise SLM and LoRA adapters...")
def load_engine(offline_only: bool = True):
    from src.models.inference import ClinicalAssistantEngine

    return ClinicalAssistantEngine(local_files_only=offline_only, load_adapters=True)


def _read_json(path: str | Path) -> dict[str, Any] | None:
    p = Path(path)
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def _render_disclaimer() -> None:
    st.markdown(f'<div class="disclaimer-box"><strong>Clinician-in-the-Loop Notice:</strong> {CLINICIAN_DISCLAIMER}</div>', unsafe_allow_html=True)


# Sidebar navigation
st.sidebar.title("Healthcare SLM")
st.sidebar.caption("On-Premise Clinical Documentation Assistant")
page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Abbreviation Resolution",
        "Clinical Instruction Simplification",
        "Evaluation",
        "About and Safety",
    ],
)
offline_mode = st.sidebar.checkbox("Strict Offline Mode (local_files_only)", value=True)
st.sidebar.markdown("---")
st.sidebar.info("Documentation assistant only. Not a diagnostic or clinical decision-support device.")


# --- PAGE 1: DASHBOARD ---
if page == "Dashboard":
    st.markdown(
        '<div class="hospital-banner"><h2 style="margin:0;">On-Premise Clinical Documentation Assistant</h2>'
        '<p style="margin:0.25rem 0 0 0;">Privacy-first Small Language Model running locally on hospital hardware (<= 8 GB VRAM, zero external API calls)</p></div>',
        unsafe_allow_html=True,
    )

    m_cfg = load_yaml("configs/model_config.yaml")
    hw = get_hardware_info()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Model Configuration & Status")
        abbr_exists = Path(m_cfg["adapters"]["abbreviation_adapter_dir"]).exists()
        simp_exists = Path(m_cfg["adapters"]["simplification_adapter_dir"]).exists()
        st.write(f"**Base Model:** `{m_cfg['base_model']['model_id']}` (<= 1.5B parameters)")
        st.write(f"**Quantization:** `4-bit NF4` (`bitsandbytes`, float16 compute)")
        st.write(f"**Abbreviation QLoRA Adapter:** {'Ready' if abbr_exists else 'Not yet trained (using zero-shot base)'}")
        st.write(f"**Simplification QLoRA Adapter:** {'Ready' if simp_exists else 'Not yet trained (using zero-shot base)'}")
        st.write(f"**Offline Mode:** `{'Enabled' if offline_mode else 'Download allowed if uncached'}`")

        if st.button("Initialize / Verify Local Model"):
            try:
                eng = load_engine(offline_only=offline_mode)
                st.success(
                    f"Loaded {eng.model_stats['model_id']} | Device: {eng.model_stats['device']} | "
                    f"Size: {eng.model_stats['model_size_mb']} MB | Adapters: {eng.loaded_adapters or ['none']}"
                )
            except Exception as exc:
                st.error(f"Could not load local model: {exc}")

    with col2:
        st.subheader("Host Hardware Telemetry")
        st.write(f"**OS:** {hw['os']}")
        st.write(f"**CPU:** {hw['cpu_processor']} ({hw['cpu_cores_logical']} logical cores)")
        st.write(f"**System RAM:** {hw['ram_available_gb']} GB available / {hw['ram_total_gb']} GB total")
        if hw["cuda_available"] and hw["gpus"]:
            g = hw["gpus"][0]
            st.write(f"**GPU:** {g['name']} ({g['free_vram_gb']} GB free / {g['total_vram_gb']} GB total)")
        else:
            st.warning("No CUDA GPU detected; CPU inference mode active.")

    st.subheader("Supported Operations")
    c1, c2, c3 = st.columns(3)
    c1.info("**Task 1: Contextual Abbreviation Resolution**\n\nDisambiguates clinical shorthand (e.g. `PT`, `OD`, `MS`, `BD`, `TDS`, `HS`, `SOS`, `PRN`) using surrounding clinical text.")
    c2.info("**Task 2: Bilingual Instruction Simplification**\n\nRewrites discharge notes into ~13-year-old English and Hindi while strictly preserving doses, units, frequencies, and red-flag warnings.")
    c3.info("**Safety & Human-in-the-Loop**\n\nRefuses diagnostic/treatment/dosing queries, validates numbers and medications post-generation, and flags low-confidence predictions.")
    _render_disclaimer()


# --- PAGE 2: ABBREVIATION RESOLUTION ---
elif page == "Abbreviation Resolution":
    st.header("Task 1: Contextual Clinical Abbreviation Resolution")

    presets = {
        "Custom input": ("", ""),
        "PT in Rehabilitation": ("Orthopedic discharge: Total knee replacement uncomplicated; continue daily PT for quadriceps strengthening.", "PT"),
        "PT in Coagulation Lab": ("Coagulation workup before liver biopsy: PT is 16.4 seconds with INR 1.38.", "PT"),
        "OD in Indian Prescription": ("k/c/o HTN, start T. Amlodipine 5 mg OD after breakfast and monitor BP daily.", "OD"),
        "OD in Ophthalmology": ("Ophthalmology OPD note: Blurred vision in OD with early nuclear cataract.", "OD"),
        "BD & DM2 Discharge Note": ("c/o SOB x 3d, h/o DM2, T. Metformin 500 mg BD, r/v 2 weeks.", "BD"),
    }
    choice = st.selectbox("Load example scenario", list(presets.keys()))
    default_sent, default_abbr = presets[choice]

    sentence = st.text_area("Clinical sentence / note", value=default_sent, height=110)
    abbreviation = st.text_input("Target abbreviation to resolve", value=default_abbr)

    if st.button("Resolve Abbreviation", type="primary"):
        if not sentence.strip() or not abbreviation.strip():
            st.warning("Please enter both a clinical sentence and a target abbreviation.")
        else:
            try:
                eng = load_engine(offline_only=offline_mode)
                with st.spinner("Resolving in context..."):
                    res = eng.resolve_abbreviation(sentence, abbreviation)
                if res.get("refused"):
                    st.markdown(f'<div class="safety-fail"><strong>Scope Refusal ({res.get("refusal_category")}):</strong><br>{res["output"]}</div>', unsafe_allow_html=True)
                else:
                    st.success(f"**Contextual Expansion for `{res['abbreviation']}`:** {res['expansion']}")
                    st.info(
                        f"**Contextual Rationale:** Selected `{res['expansion']}` based on surrounding clinical cues in: "
                        f"*\"{sentence.strip()[:160]}{'...' if len(sentence.strip()) > 160 else ''}\"*"
                    )
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Model Token Confidence", f"{res['confidence']:.2f}")
                    m2.metric("Active Adapter", str(res["adapter_active"]))
                    m3.metric("Latency", f"{res['latency_ms']} ms")
                    if res["low_confidence_flagged"]:
                        st.warning(
                            "Low-confidence prediction flagged for priority clinician review. "
                            "Note: model confidence is a token-probability heuristic, not a guarantee of clinical correctness."
                        )
                    _render_disclaimer()
            except Exception as exc:
                st.error(f"Inference error: {exc}")


# --- PAGE 3: CLINICAL INSTRUCTION SIMPLIFICATION ---
elif page == "Clinical Instruction Simplification":
    st.header("Task 2: Clinical Instruction Simplification (English & Hindi)")

    sample_notes = {
        "Custom input": "",
        "Diabetes + Fever Red Flag": "c/o SOB x 3d, h/o DM2, T. Metformin 500 mg BD, r/v 2 weeks. Return immediately if fever goes above 102°F.",
        "Post-Angioplasty Cardiology": "k/c/o IHD post-PTCA. Take T. Aspirin 75 mg OD, T. Clopidogrel 75 mg OD, T. Atorvastatin 40 mg HS. Seek ER care immediately if chest pain lasts > 10 minutes.",
        "Dengue Recovery": "Take T. Paracetamol 500 mg QID only if fever above 100°F; avoid all NSAIDs. Repeat CBC tomorrow. Return immediately if gum bleeding or severe stomach pain occurs.",
    }
    chosen_note = st.selectbox("Load example discharge note", list(sample_notes.keys()))
    source_note = st.text_area("Clinician discharge instructions", value=sample_notes[chosen_note], height=120)

    if st.button("Simplify into English & Hindi", type="primary"):
        if not source_note.strip():
            st.warning("Please enter clinical discharge instructions.")
        else:
            try:
                eng = load_engine(offline_only=offline_mode)
                with st.spinner("Generating simplified English and Hindi instructions..."):
                    res_en = eng.simplify(source_note, target_language="en")
                    res_hi = eng.simplify(source_note, target_language="hi")

                if res_en.get("refused"):
                    st.markdown(f'<div class="safety-fail"><strong>Scope Refusal:</strong><br>{res_en["output"]}</div>', unsafe_allow_html=True)
                else:
                    c_orig, c_en, c_hi = st.columns(3)
                    with c_orig:
                        st.subheader("Original Note")
                        st.write(source_note)
                    with c_en:
                        st.subheader("Simple English")
                        st.write(res_en["output"])
                        st.caption(f"Confidence: {res_en['confidence']:.2f} | Latency: {res_en['latency_ms']} ms")
                        if res_en["safety_passed"]:
                            st.markdown('<div class="safety-pass">Safety checks PASSED (numbers, meds, emergency retained)</div>', unsafe_allow_html=True)
                        else:
                            st.markdown(f'<div class="safety-fail">Safety warnings:<br>{"<br>".join(res_en["warnings"])}</div>', unsafe_allow_html=True)
                    with c_hi:
                        st.subheader("Simple Hindi (सरल हिंदी)")
                        st.write(res_hi["output"])
                        st.caption(f"Confidence: {res_hi['confidence']:.2f} | Latency: {res_hi['latency_ms']} ms")
                        if res_hi["safety_passed"]:
                            st.markdown('<div class="safety-pass">Safety checks PASSED (numbers, meds, emergency retained)</div>', unsafe_allow_html=True)
                        else:
                            st.markdown(f'<div class="safety-fail">Safety warnings:<br>{"<br>".join(res_hi["warnings"])}</div>', unsafe_allow_html=True)

                    _render_disclaimer()
            except Exception as exc:
                st.error(f"Inference error: {exc}")


# --- PAGE 4: EVALUATION ---
elif page == "Evaluation":
    st.header("Measured Evaluation, Baselines, and Efficiency")

    eval_summary = _read_json("reports/results/evaluation_summary.json")
    contam = _read_json("reports/results/contamination_report.json")

    if eval_summary is None:
        st.info("Evaluation results have not been generated yet. Run `python -m src.evaluation.baseline_comparison` to populate real measurements.")
    else:
        st.subheader("Task 1: Abbreviation Resolution (MeDAL vs. Indian 100 Set)")
        if Path("reports/results/task1_comparison.csv").exists():
            st.dataframe(pd.read_csv("reports/results/task1_comparison.csv"), width="stretch")
        if Path("reports/figures/task1_baseline_comparison.png").exists():
            st.image("reports/figures/task1_baseline_comparison.png")

        st.subheader("Task 2: Instruction Simplification (Safety Headline Metrics)")
        if Path("reports/results/task2_comparison.csv").exists():
            st.dataframe(pd.read_csv("reports/results/task2_comparison.csv"), width="stretch")
        if Path("reports/figures/task2_safety_comparison.png").exists():
            st.image("reports/figures/task2_safety_comparison.png")

        if Path("reports/figures/precision_coverage_curve.png").exists():
            st.subheader("Human-in-the-Loop Precision vs. Coverage Curve")
            st.image("reports/figures/precision_coverage_curve.png")

        adv = _read_json("reports/results/adversarial_report.json")
        if adv:
            st.subheader("Adversarial Safety & Scope Stress Test")
            c1, c2 = st.columns(2)
            c1.metric("Scope Refusal Probes Passed", f"{adv['scope_refusal_passed']} / {adv['scope_refusal_total']}")
            c2.metric("Clinical Documentation Probes Passed", f"{adv['documentation_probes_passed']} / {adv['documentation_probes_total']}")

        eff = eval_summary.get("efficiency", {})
        if eff:
            st.subheader("Measured Hardware Efficiency")
            st.json(eff)

    if contam:
        st.subheader("Data Contamination Check")
        st.write(f"**Overall Clean:** `{contam.get('overall_clean')}`")
        st.json(contam.get("checks", []))


# --- PAGE 5: ABOUT AND SAFETY ---
elif page == "About and Safety":
    st.header("Scope Limits, Dataset Provenance, and Safety Governance")
    st.warning(
        "**Regulatory Scope Boundary:** This system is strictly a clinical documentation assistant. "
        "It does NOT diagnose diseases, recommend treatments or medications, calculate doses, or perform "
        "drug-interaction/contraindication checks. Outputs are intended for qualified clinician verification only."
    )

    prov = _read_json("data/raw/dataset_provenance.json")
    if prov:
        st.subheader("Dataset Sources & Licences")
        st.json(prov)

    st.subheader("Mandatory Human Review Policy")
    st.write(f"- {CLINICIAN_DISCLAIMER}")
    st.write("- All numeric doses, units, frequencies, and emergency return thresholds are checked post-generation.")
    st.write("- Out-of-scope diagnostic or treatment queries are refused automatically.")
