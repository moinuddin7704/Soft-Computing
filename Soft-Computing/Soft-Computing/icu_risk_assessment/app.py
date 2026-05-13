"""
ICU Patient Risk Assessment System — Main Streamlit App
Professional presentation-ready UI with full-page content
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from fuzzy_module import compute_fuzzy_risk, plot_membership_functions, compute_vital_contributions
from ann_module import predict as ann_predict, load_model, train_ann_model
import os, time

st.set_page_config(page_title="ICU Risk Assessment System", page_icon="🏥", layout="wide", initial_sidebar_state="expanded")

# ═══════════════════════════════════════
# CSS — Professional, readable, full-page
# ═══════════════════════════════════════
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
    :root {
        --bg: #060B18; --card: #0D1525; --card2: #111C2E;
        --border: #1E3048; --border-h: #2E6FBA;
        --white: #FFFFFF; --t1: #F1F5F9; --t2: #CBD5E1; --t3: #94A3B8; --t4: #64748B;
        --green: #22C55E; --amber: #FBBF24; --red: #EF4444; --purple: #A855F7; --cyan: #22D3EE; --blue: #3B82F6;
    }
    .stApp { font-family: 'Inter', sans-serif; }
    
    /* Force all streamlit text bright */
    .stApp, .stApp p, .stApp span, .stApp label, .stApp div { color: #E2E8F0 !important; }
    .stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: #FFFFFF !important; font-weight: 700 !important; }
    .stExpander summary span { color: #FFFFFF !important; font-size: 1.05rem !important; font-weight: 700 !important; }
    section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] div { color: #E2E8F0 !important; }
    
    /* Header */
    .hdr { background: linear-gradient(160deg, #0B1426, #132238, #0F1D30); border: 1.5px solid #1E3048;
        border-radius: 18px; padding: 1.8rem 2rem 1.5rem; text-align: center; position: relative; overflow: hidden; margin-bottom: 1.5rem; }
    .hdr::before { content:''; position:absolute; top:0; left:0; right:0; height:4px;
        background: linear-gradient(90deg, #22D3EE, #3B82F6, #A855F7, #EF4444, #FBBF24, #22C55E, #22D3EE);
        background-size: 300% 100%; animation: hdr-shift 5s linear infinite; }
    @keyframes hdr-shift { 0%{background-position:0% 0} 100%{background-position:300% 0} }
    .hdr-icon { font-size: 2.8rem; margin-bottom: 0.3rem; }
    .hdr-title { font-size: 2.2rem; font-weight: 900; color: #FFFFFF !important;
        background: linear-gradient(135deg, #22D3EE, #3B82F6, #A855F7);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0.2rem; }
    .hdr-sub { font-size: 0.95rem; color: #94A3B8 !important; font-weight: 500; letter-spacing: 2px; text-transform: uppercase; }
    .hdr-pills { margin-top: 0.8rem; display: flex; justify-content: center; gap: 0.6rem; flex-wrap: wrap; }
    .hdr-pill { display:inline-block; padding: 0.28rem 0.9rem; border-radius: 20px; font-size: 0.72rem;
        font-weight: 700; letter-spacing: 1px; border: 1px solid; }
    .pill-fuzzy { background: #3B82F620; color: #60A5FA !important; border-color: #3B82F640; }
    .pill-ann { background: #A855F720; color: #C084FC !important; border-color: #A855F740; }
    .pill-hybrid { background: #22C55E20; color: #4ADE80 !important; border-color: #22C55E40; }

    /* Cards */
    .card { background: linear-gradient(145deg, #0D1525, #0A1020); border: 1.5px solid #1E3048;
        border-radius: 14px; padding: 1.3rem; transition: all 0.25s ease; }
    .card:hover { border-color: #2E6FBA; transform: translateY(-1px); box-shadow: 0 6px 20px rgba(59,130,246,0.08); }
    .card-label { font-size: 0.78rem; color: #94A3B8 !important; font-weight: 700; text-transform: uppercase; letter-spacing: 1.5px; margin-bottom: 0.3rem; }
    .card-val { font-size: 2rem; font-weight: 800; color: #FFFFFF !important; line-height: 1.15; }
    .card-sub { font-size: 0.82rem; color: #64748B !important; font-weight: 500; }

    /* Colored top accents */
    .accent-top { position: relative; }
    .accent-top::before { content:''; position:absolute; top:0; left:0; right:0; height:3px; border-radius:14px 14px 0 0; }
    .at-blue::before { background: linear-gradient(90deg, #3B82F6, #22D3EE); }
    .at-purple::before { background: linear-gradient(90deg, #A855F7, #C084FC); }
    .at-green::before { background: linear-gradient(90deg, #22C55E, #4ADE80); }
    .at-red::before { background: linear-gradient(90deg, #EF4444, #FB7185); }
    .at-amber::before { background: linear-gradient(90deg, #FBBF24, #FCD34D); }
    .at-cyan::before { background: linear-gradient(90deg, #22D3EE, #67E8F9); }

    /* Risk badges */
    .badge-wrap { text-align: center; margin: 1rem 0; }
    .rbadge { display:inline-block; padding: 0.9rem 3rem; border-radius: 60px; font-size: 1.7rem;
        font-weight: 900; letter-spacing: 3px; text-transform: uppercase; }
    .rb-low { background: #166534; color: #FFFFFF !important; border: 2.5px solid #22C55E;
        box-shadow: 0 0 24px #22C55E40; text-shadow: 0 1px 4px #00000080; }
    .rb-moderate { background: #B45309; color: #FFFFFF !important; border: 2.5px solid #FBBF24;
        box-shadow: 0 0 24px #FBBF2440; text-shadow: 0 1px 4px #00000080; }
    .rb-high { background: #B91C1C; color: #FFFFFF !important; border: 2.5px solid #EF4444;
        box-shadow: 0 0 24px #EF444440; text-shadow: 0 1px 4px #00000080; animation: glow-r 2s infinite; }
    @keyframes glow-r { 0%,100%{box-shadow:0 0 20px #EF444430} 50%{box-shadow:0 0 40px #EF444460} }
    .rb-critical { background: #7E22CE; color: #FFFFFF !important; border: 2.5px solid #A855F7;
        box-shadow: 0 0 30px #A855F750; text-shadow: 0 1px 4px #00000080; animation: pulse-c 1.3s infinite; }
    @keyframes pulse-c { 0%,100%{box-shadow:0 0 24px #A855F740;transform:scale(1)} 50%{box-shadow:0 0 50px #A855F770;transform:scale(1.02)} }

    /* Gauge */
    .gauge-bg { background: #111C2E; border-radius: 10px; padding: 3px; border: 1px solid #1E3048; overflow: hidden; }
    .gauge-bar { height: 26px; border-radius: 8px; transition: width 0.7s ease; position: relative; }
    .gauge-bar::after { content:''; position:absolute; inset:0; border-radius:8px;
        background: linear-gradient(90deg, transparent, #ffffff20, transparent); background-size:200% 100%; animation: shine 2.5s infinite; }
    @keyframes shine { 0%{background-position:-200% 0} 100%{background-position:200% 0} }
    .gauge-ticks { display:flex; justify-content:space-between; margin-top:5px; }
    .gauge-ticks span { font-size: 0.73rem; font-weight: 700; }

    /* Recommendation */
    .rec { background: #0D1525; border-left: 5px solid; border-radius: 0 14px 14px 0;
        padding: 1.2rem 1.5rem; margin: 1rem 0; }
    .rec p { font-size: 1.05rem !important; line-height: 1.7 !important; font-weight: 500 !important; color: #F1F5F9 !important; margin: 0 !important; }
    .rec-low { border-color: #22C55E; } .rec-mod { border-color: #FBBF24; }
    .rec-high { border-color: #EF4444; } .rec-crit { border-color: #A855F7; }

    /* Vital cards */
    .vcard { background: #0D1525; border: 1.5px solid #1E3048; border-radius: 14px;
        padding: 1.1rem 0.6rem; text-align: center; transition: all 0.25s ease; }
    .vcard:hover { transform: translateY(-2px); box-shadow: 0 8px 24px #00000030; }
    .vcard-bad { border-color: #EF4444; box-shadow: 0 0 12px #EF444415; }
    .vcard-ok { border-color: #22C55E40; }
    .vcard-icon { font-size: 1.5rem; margin-bottom: 0.15rem; }
    .vcard-name { font-size: 0.72rem; color: #94A3B8 !important; font-weight: 700; text-transform: uppercase; letter-spacing: 0.8px; }
    .vcard-num { font-size: 1.7rem; font-weight: 800; margin: 0.25rem 0; }
    .vcard-num-ok { color: #22C55E !important; }
    .vcard-num-bad { color: #EF4444 !important; }
    .chip { display:inline-block; padding: 0.2rem 0.6rem; border-radius: 16px; font-size: 0.7rem; font-weight: 800; letter-spacing: 0.5px; }
    .chip-ok { background: #22C55E20; color: #22C55E !important; border: 1px solid #22C55E35; }
    .chip-bad { background: #EF444420; color: #EF4444 !important; border: 1px solid #EF444435; }
    .vcard-range { font-size: 0.68rem; color: #64748B !important; margin-top: 0.3rem; }

    /* Prob cards */
    .pcard { background: #0D1525; border: 1.5px solid #1E3048; border-radius: 12px; padding: 0.9rem; text-align: center; }
    .pcard-active { border-width: 2.5px; }
    .pcard-lbl { font-size: 0.78rem; color: #CBD5E1 !important; font-weight: 600; }
    .pcard-val { font-size: 1.5rem; font-weight: 800; }
    .pbar-bg { background: #111C2E; border-radius: 5px; height: 8px; margin-top: 6px; overflow: hidden; }
    .pbar { height: 100%; border-radius: 5px; }

    /* Section dividers */
    .sec-title { display:flex; align-items:center; gap:0.5rem; margin: 1.4rem 0 0.8rem; padding-bottom: 0.5rem; border-bottom: 1px solid #1E3048; }
    .sec-title span:first-child { font-size: 1.2rem; }
    .sec-title span:last-child { font-size: 1.05rem; font-weight: 700; color: #FFFFFF !important; }

    /* Pipeline */
    .pipeline { display: flex; align-items: center; justify-content: center; gap: 0; margin: 1.2rem 0; flex-wrap: wrap; }
    .pipe-step { background: #0D1525; border: 1.5px solid #1E3048; border-radius: 12px;
        padding: 0.8rem 1.2rem; text-align: center; min-width: 140px; }
    .pipe-step-icon { font-size: 1.4rem; margin-bottom: 0.2rem; }
    .pipe-step-title { font-size: 0.75rem; font-weight: 700; color: #FFFFFF !important; text-transform: uppercase; letter-spacing: 0.5px; }
    .pipe-step-desc { font-size: 0.65rem; color: #94A3B8 !important; margin-top: 0.15rem; }
    .pipe-arrow { font-size: 1.2rem; color: #3B82F6 !important; margin: 0 0.3rem; font-weight: 900; }

    /* About cards */
    .abt { background: #0D1525; border: 1.5px solid #1E3048; border-radius: 14px; padding: 1.4rem; }
    .abt h4 { margin-bottom: 0.5rem !important; }
    .abt p { font-size: 0.88rem !important; line-height: 1.75 !important; color: #CBD5E1 !important; }

    /* Sidebar */
    section[data-testid="stSidebar"] { background: linear-gradient(180deg, #060B18 0%, #0D1525 100%); border-right: 1px solid #1E3048; }
    .sidebar-hdr { text-align: center; padding: 0.3rem 0 0.8rem; }
    .sidebar-hdr-title { font-size: 1.15rem; font-weight: 800; color: #FFFFFF !important; }
    .sidebar-hdr-sub { font-size: 0.75rem; color: #94A3B8 !important; margin-top: 2px; }
    .sb-indicator { font-size: 0.82rem; font-weight: 700; margin-bottom: 0.6rem; }
    .sb-ok { color: #22C55E !important; }
    .sb-bad { color: #EF4444 !important; }

    /* Info grid for empty state */
    .info-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin: 1rem 0; }
    .info-item { background: #0D1525; border: 1.5px solid #1E3048; border-radius: 12px; padding: 1.1rem; }
    .info-item:hover { border-color: #2E6FBA; }
    .info-item-icon { font-size: 1.6rem; margin-bottom: 0.3rem; }
    .info-item-title { font-size: 0.9rem; font-weight: 700; color: #FFFFFF !important; margin-bottom: 0.25rem; }
    .info-item-desc { font-size: 0.8rem; color: #94A3B8 !important; line-height: 1.6; }

    /* Footer */
    .foot { text-align: center; padding: 1.5rem 0 0.8rem; color: #475569 !important; font-size: 0.78rem; border-top: 1px solid #1E3048; margin-top: 1.5rem; }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════
# SESSION & MODEL
# ═══════════════════════════════════════
if 'assessed' not in st.session_state: st.session_state.assessed = False
if 'results' not in st.session_state: st.session_state.results = None

@st.cache_resource
def ensure_model_ready():
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model.pkl')
    if not os.path.exists(model_path):
        with st.spinner("🧠 Training ANN model..."): train_ann_model(verbose=False)
    return True
ensure_model_ready()

# ═══════════════════════════════════════
# HEADER
# ═══════════════════════════════════════
st.markdown("""
<div class="hdr">
    <div class="hdr-icon">🏥</div>
    <div class="hdr-title">ICU Patient Risk Assessment System</div>
    <div class="hdr-sub">Powered by Fuzzy Logic & Artificial Neural Networks</div>
    <div class="hdr-pills">
        <span class="hdr-pill pill-fuzzy">🔀 FUZZY LOGIC</span>
        <span class="hdr-pill pill-ann">🧠 ANN CLASSIFIER</span>
        <span class="hdr-pill pill-hybrid">⚡ NEURO-FUZZY HYBRID</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════
with st.sidebar:
    st.markdown("""<div class="sidebar-hdr"><div class="sidebar-hdr-title">🩺 Patient Vitals Input</div>
        <div class="sidebar-hdr-sub">Adjust sliders & click Assess Risk</div></div>""", unsafe_allow_html=True)
    st.markdown("---")

    def sb_status(ok, rng):
        cls = "sb-ok" if ok else "sb-bad"
        icon = "✅" if ok else "⚠️"
        label = "Normal" if ok else "Abnormal"
        return f'<div class="sb-indicator {cls}">{icon} {label} &nbsp;·&nbsp; <span style="color:#64748B !important">{rng}</span></div>'

    st.markdown("**❤️ Heart Rate**")
    heart_rate = st.slider("Heart Rate (bpm)", 40, 180, 75, key="hr")
    st.markdown(sb_status(60 <= heart_rate <= 100, "60–100 bpm"), unsafe_allow_html=True)

    st.markdown("**🫀 Systolic Blood Pressure**")
    blood_pressure = st.slider("Systolic BP (mmHg)", 60, 200, 110, key="bp")
    st.markdown(sb_status(90 <= blood_pressure <= 120, "90–120 mmHg"), unsafe_allow_html=True)

    st.markdown("**🫁 SpO₂ (Oxygen Saturation)**")
    spo2 = st.slider("SpO₂ (%)", 70, 100, 98, key="spo2")
    st.markdown(sb_status(spo2 >= 95, "95–100%"), unsafe_allow_html=True)

    st.markdown("**🌡️ Body Temperature**")
    temperature = st.slider("Temperature (°F)", 95.0, 106.0, 98.6, 0.1, key="temp")
    st.markdown(sb_status(97.0 <= temperature <= 99.0, "97–99 °F"), unsafe_allow_html=True)

    st.markdown("**💨 Respiratory Rate**")
    resp_rate = st.slider("Resp Rate (breaths/min)", 8, 40, 16, key="rr")
    st.markdown(sb_status(12 <= resp_rate <= 20, "12–20 b/min"), unsafe_allow_html=True)

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1: assess_btn = st.button("🔍 Assess Risk", type="primary", use_container_width=True)
    with c2: reset_btn = st.button("🔄 Reset", use_container_width=True)
    if reset_btn:
        st.session_state.assessed = False; st.session_state.results = None; st.rerun()

# ═══════════════════════════════════════
# ASSESS
# ═══════════════════════════════════════
if assess_btn:
    vitals = {'heart_rate': heart_rate, 'blood_pressure': blood_pressure, 'spo2': spo2, 'temperature': temperature, 'resp_rate': resp_rate}
    with st.spinner("🧮 Running Fuzzy + ANN analysis..."):
        fuzzy_result = compute_fuzzy_risk(vitals)
        ann_result = ann_predict(vitals, fuzzy_result['fuzzy_risk_score'])
    st.session_state.results = {'vitals': vitals, 'fuzzy': fuzzy_result, 'ann': ann_result}
    st.session_state.assessed = True

# ═══════════════════════════════════════
# RESULTS
# ═══════════════════════════════════════
if st.session_state.assessed and st.session_state.results:
    res = st.session_state.results; fuzzy = res['fuzzy']; ann = res['ann']; vitals = res['vitals']
    rl = ann['predicted_label']; rc = rl.lower()
    emojis = {'low':'✅','moderate':'🔶','high':'🔴','critical':'🚨'}

    # Badge
    st.markdown(f'<div class="badge-wrap"><div class="rbadge rb-{rc}">{emojis.get(rc,"")} {rl} RISK</div></div>', unsafe_allow_html=True)

    # Top stats
    c1,c2,c3 = st.columns(3)
    with c1:
        st.markdown(f'<div class="card accent-top at-blue"><div class="card-label">🧮 Fuzzy Risk Score</div><div class="card-val">{fuzzy["fuzzy_risk_score"]:.1f} <span class="card-sub">/ 100</span></div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="card accent-top at-purple"><div class="card-label">🧠 ANN Confidence</div><div class="card-val">{ann["confidence"]:.1f}<span class="card-sub">%</span></div></div>', unsafe_allow_html=True)
    with c3:
        ac=len(fuzzy['abnormal_vitals']); acl="at-red" if ac>0 else "at-green"; acv="#EF4444" if ac>0 else "#22C55E"
        st.markdown(f'<div class="card accent-top {acl}"><div class="card-label">⚡ Abnormal Vitals</div><div class="card-val" style="color:{acv} !important">{ac} <span class="card-sub">/ 5</span></div></div>', unsafe_allow_html=True)

    # Gauge
    s = fuzzy['fuzzy_risk_score']
    gc = "#22C55E" if s<30 else "#FBBF24" if s<55 else "#EF4444" if s<80 else "#A855F7"
    st.markdown(f"""
    <div style="margin:1rem 0;">
        <div style="display:flex; justify-content:space-between; margin-bottom:5px;">
            <span style="color:#CBD5E1 !important; font-size:0.85rem; font-weight:700; letter-spacing:1px;">FUZZY RISK GAUGE</span>
            <span style="color:{gc} !important; font-weight:800; font-size:1.1rem;">{s:.1f}%</span></div>
        <div class="gauge-bg"><div class="gauge-bar" style="width:{s}%; background:linear-gradient(90deg,{gc}cc,{gc});"></div></div>
        <div class="gauge-ticks">
            <span style="color:#22C55E !important">Low (0)</span><span style="color:#FBBF24 !important">Moderate (30)</span>
            <span style="color:#EF4444 !important">High (55)</span><span style="color:#A855F7 !important">Critical (80+)</span></div>
    </div>""", unsafe_allow_html=True)

    # Recommendation
    rmap = {'Low':("Patient vitals are stable. Continue routine monitoring. No immediate intervention required.","rec-low"),
            'Moderate':("Some vitals are outside normal range. Increase monitoring frequency and consider diagnostic tests.","rec-mod"),
            'High':("Multiple vitals are at concerning levels. Immediate clinical attention and intervention required.","rec-high"),
            'Critical':("ALERT: Patient is in critical condition. Emergency medical intervention needed immediately.","rec-crit")}
    rt,rcl = rmap.get(rl,rmap['Low'])
    st.markdown(f'<div class="rec {rcl}"><p><strong>📋 Clinical Recommendation:</strong> {rt}</p></div>', unsafe_allow_html=True)

    # Vitals
    st.markdown('<div class="sec-title"><span>📊</span><span>Vital Signs Status</span></div>', unsafe_allow_html=True)
    vdn = {'heart_rate':('❤️','Heart Rate','bpm'),'blood_pressure':('🫀','Systolic BP','mmHg'),'spo2':('🫁','SpO₂','%'),'temperature':('🌡️','Temperature','°F'),'resp_rate':('💨','Resp Rate','b/min')}
    vc = st.columns(5)
    for i,(vk,(ico,nm,un)) in enumerate(vdn.items()):
        with vc[i]:
            d=fuzzy['vital_details'][vk]; bad=vk in fuzzy['abnormal_vitals']
            cc="vcard-bad" if bad else "vcard-ok"; nc="vcard-num-bad" if bad else "vcard-num-ok"
            sc="chip-bad" if bad else "chip-ok"; vv=f"{d['value']}°F" if vk=='temperature' else str(d['value'])
            st.markdown(f'<div class="vcard {cc}"><div class="vcard-icon">{ico}</div><div class="vcard-name">{nm}</div><div class="vcard-num {nc}">{vv}</div><div class="chip {sc}">{d["status"]}</div><div class="vcard-range">{d["range"][0]}–{d["range"][1]} {un}</div></div>', unsafe_allow_html=True)

    # ANN Probabilities
    st.markdown('<div class="sec-title"><span>🧠</span><span>ANN Classification Probabilities</span></div>', unsafe_allow_html=True)
    pc = st.columns(4)
    pcol = {'Low':'#22C55E','Moderate':'#FBBF24','High':'#EF4444','Critical':'#A855F7'}
    for i,(lbl,prob) in enumerate(ann['all_probabilities'].items()):
        with pc[i]:
            col=pcol[lbl]; act="pcard-active" if lbl==ann['predicted_label'] else ""
            bs=f"border-color:{col};" if lbl==ann['predicted_label'] else ""
            st.markdown(f'<div class="pcard {act}" style="{bs}"><div class="pcard-lbl">{lbl}</div><div class="pcard-val" style="color:{col} !important">{prob}%</div><div class="pbar-bg"><div class="pbar" style="width:{prob}%;background:{col};"></div></div></div>', unsafe_allow_html=True)

    # Pipeline
    st.markdown('<div class="sec-title"><span>⚙️</span><span>How the Hybrid System Works</span></div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="pipeline">
        <div class="pipe-step"><div class="pipe-step-icon">📥</div><div class="pipe-step-title">Input</div><div class="pipe-step-desc">5 Vital Signs</div></div>
        <span class="pipe-arrow">→</span>
        <div class="pipe-step"><div class="pipe-step-icon">🔀</div><div class="pipe-step-title">Fuzzify</div><div class="pipe-step-desc">Membership Fn</div></div>
        <span class="pipe-arrow">→</span>
        <div class="pipe-step"><div class="pipe-step-icon">📐</div><div class="pipe-step-title">Rules</div><div class="pipe-step-desc">20 IF-THEN</div></div>
        <span class="pipe-arrow">→</span>
        <div class="pipe-step"><div class="pipe-step-icon">📊</div><div class="pipe-step-title">Defuzzify</div><div class="pipe-step-desc">Centroid</div></div>
        <span class="pipe-arrow">→</span>
        <div class="pipe-step"><div class="pipe-step-icon">🧠</div><div class="pipe-step-title">ANN</div><div class="pipe-step-desc">MLP 64→32</div></div>
        <span class="pipe-arrow">→</span>
        <div class="pipe-step"><div class="pipe-step-icon">🎯</div><div class="pipe-step-title">Result</div><div class="pipe-step-desc">Risk Class</div></div>
    </div>""", unsafe_allow_html=True)

    # Fuzzy plots
    st.markdown("---")
    with st.expander("📈 Fuzzy Membership Function Plots", expanded=True):
        st.markdown("Each plot shows how the patient's vital value (**red dashed line**) maps to fuzzy membership degrees (low, normal, high).")
        plots = plot_membership_functions(vitals)
        for i in range(0, len(plots), 2):
            cols = st.columns(2)
            for j in range(2):
                if i+j < len(plots):
                    with cols[j]: st.pyplot(plots[i+j][1])
                    plt.close(plots[i+j][1])

    with st.expander("📊 Vital Contribution Analysis", expanded=True):
        st.markdown("Shows which vital signs are the **biggest risk drivers** — larger bars indicate greater contribution to the overall fuzzy risk score.")
        contributions = compute_vital_contributions(vitals)
        fig, ax = plt.subplots(figsize=(9, 4))
        fig.patch.set_facecolor('#060B18'); ax.set_facecolor('#060B18')
        labs,vals,cols=[],[],[]
        bcs=['#3B82F6','#22D3EE','#A855F7','#FBBF24','#22C55E']
        for idx,(v,c) in enumerate(contributions.items()):
            labs.append(vdn.get(v,('',v,''))[1]); vals.append(c); cols.append(bcs[idx%5])
        bars=ax.barh(labs,vals,color=cols,height=0.55,edgecolor='none')
        for bar,val in zip(bars,vals):
            ax.text(bar.get_width()+1, bar.get_y()+bar.get_height()/2, f'{val:.1f}%', va='center', color='#F1F5F9', fontsize=11, fontweight='bold')
        ax.set_xlabel('Contribution to Risk (%)', color='#CBD5E1', fontsize=11, fontweight='600')
        ax.set_title('Vital Sign Risk Contributions', color='#FFFFFF', fontsize=14, fontweight='bold')
        ax.tick_params(colors='#CBD5E1', labelsize=10)
        for sp in ['top','right']: ax.spines[sp].set_visible(False)
        for sp in ['bottom','left']: ax.spines[sp].set_color('#1E3048')
        ax.set_xlim(0, max(vals)*1.25 if vals and max(vals)>0 else 100)
        ax.grid(True, axis='x', alpha=0.06, color='#94A3B8'); ax.invert_yaxis()
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)

# ═══════════════════════════════════════
# EMPTY STATE — fill page with useful content
# ═══════════════════════════════════════
else:
    st.markdown("""
    <div style="text-align:center; padding: 2rem 0 1rem;">
        <div style="font-size:3.5rem; margin-bottom:0.5rem;">🩺</div>
        <div style="font-size:1.4rem; font-weight:700; color:#FFFFFF !important; margin-bottom:0.3rem;">Enter Patient Vitals to Begin Assessment</div>
        <div style="font-size:0.95rem; color:#94A3B8 !important; max-width:500px; margin:0 auto; line-height:1.7;">
            Adjust the vital sign sliders in the sidebar and click <strong style="color:#3B82F6 !important;">Assess Risk</strong> to run the hybrid Fuzzy Logic + ANN analysis.</div>
    </div>""", unsafe_allow_html=True)

    # Pipeline diagram
    st.markdown('<div class="sec-title"><span>⚙️</span><span>System Pipeline — How It Works</span></div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="pipeline">
        <div class="pipe-step"><div class="pipe-step-icon">📥</div><div class="pipe-step-title">Input</div><div class="pipe-step-desc">5 Vital Signs</div></div>
        <span class="pipe-arrow">→</span>
        <div class="pipe-step"><div class="pipe-step-icon">🔀</div><div class="pipe-step-title">Fuzzify</div><div class="pipe-step-desc">Membership Fn</div></div>
        <span class="pipe-arrow">→</span>
        <div class="pipe-step"><div class="pipe-step-icon">📐</div><div class="pipe-step-title">20 Rules</div><div class="pipe-step-desc">IF-THEN Logic</div></div>
        <span class="pipe-arrow">→</span>
        <div class="pipe-step"><div class="pipe-step-icon">📊</div><div class="pipe-step-title">Defuzzify</div><div class="pipe-step-desc">Centroid Method</div></div>
        <span class="pipe-arrow">→</span>
        <div class="pipe-step"><div class="pipe-step-icon">🧠</div><div class="pipe-step-title">ANN</div><div class="pipe-step-desc">MLP (64→32)</div></div>
        <span class="pipe-arrow">→</span>
        <div class="pipe-step"><div class="pipe-step-icon">🎯</div><div class="pipe-step-title">Risk Class</div><div class="pipe-step-desc">4 Categories</div></div>
    </div>""", unsafe_allow_html=True)

    # Feature grid
    st.markdown('<div class="sec-title"><span>🔬</span><span>System Features</span></div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-grid">
        <div class="info-item"><div class="info-item-icon">🔀</div><div class="info-item-title">Fuzzy Logic Engine</div>
            <div class="info-item-desc">Mamdani-type inference with 20 expert rules and triangular membership functions. Handles uncertainty in medical data using centroid defuzzification.</div></div>
        <div class="info-item"><div class="info-item-icon">🧠</div><div class="info-item-title">Neural Network Classifier</div>
            <div class="info-item-desc">Multi-Layer Perceptron with 64→32 hidden neurons, ReLU activation, Adam optimizer. Trained on 2000 synthetic ICU samples with ~95% accuracy.</div></div>
        <div class="info-item"><div class="info-item-icon">⚡</div><div class="info-item-title">Hybrid Integration</div>
            <div class="info-item-desc">The fuzzy risk score becomes the 6th input feature for the ANN, creating a true Neuro-Fuzzy hybrid that combines expert knowledge with learned patterns.</div></div>
        <div class="info-item"><div class="info-item-icon">📊</div><div class="info-item-title">Visual Analytics</div>
            <div class="info-item-desc">Interactive membership function plots, risk contribution charts, real-time vital status indicators, and confidence probability breakdowns.</div></div>
    </div>""", unsafe_allow_html=True)

    # Input ranges table
    st.markdown('<div class="sec-title"><span>📋</span><span>Monitored Vital Signs</span></div>', unsafe_allow_html=True)
    tc1,tc2,tc3,tc4,tc5 = st.columns(5)
    vitals_info = [
        ('❤️','Heart Rate','60–100','bpm', tc1),
        ('🫀','Systolic BP','90–120','mmHg', tc2),
        ('🫁','SpO₂','95–100','%', tc3),
        ('🌡️','Temperature','97–99','°F', tc4),
        ('💨','Resp Rate','12–20','b/min', tc5),
    ]
    for ico,nm,rng,un,col in vitals_info:
        with col:
            st.markdown(f'<div class="vcard vcard-ok"><div class="vcard-icon">{ico}</div><div class="vcard-name">{nm}</div><div class="vcard-num vcard-num-ok">—</div><div class="chip chip-ok">AWAITING</div><div class="vcard-range">Normal: {rng} {un}</div></div>', unsafe_allow_html=True)

    # Risk levels
    st.markdown('<div class="sec-title"><span>🎯</span><span>Risk Classification Levels</span></div>', unsafe_allow_html=True)
    rc1,rc2,rc3,rc4 = st.columns(4)
    risk_info = [
        ('✅','LOW','0–29','Stable, routine monitoring','#22C55E',rc1),
        ('🔶','MODERATE','30–54','Increased monitoring','#FBBF24',rc2),
        ('🔴','HIGH','55–79','Immediate attention','#EF4444',rc3),
        ('🚨','CRITICAL','80–100','Emergency intervention','#A855F7',rc4),
    ]
    for emo,lbl,rng,desc,col,column in risk_info:
        with column:
            st.markdown(f'<div class="card accent-top" style="text-align:center;"><div style="font-size:1.5rem;margin-bottom:0.2rem;">{emo}</div><div style="font-size:0.9rem;font-weight:800;color:{col} !important;letter-spacing:1px;">{lbl}</div><div style="font-size:0.75rem;color:#CBD5E1 !important;margin:0.3rem 0;">Score: {rng}</div><div style="font-size:0.72rem;color:#94A3B8 !important;">{desc}</div></div>', unsafe_allow_html=True)

# ═══════════════════════════════════════
# ABOUT
# ═══════════════════════════════════════
st.markdown("---")
with st.expander("ℹ️ About This System", expanded=False):
    a1,a2 = st.columns(2)
    with a1:
        st.markdown("""<div class="abt"><h4 style="color:#22D3EE !important;">🔀 Fuzzy Logic Engine</h4>
            <p>Uses <strong>Mamdani-type</strong> inference with 20 IF-THEN rules. Patient vitals are fuzzified into linguistic terms (low, normal, high) using <strong>triangular membership functions</strong>. The aggregated output is defuzzified via the <strong>centroid method</strong> to produce a continuous risk score from 0 to 100.</p></div>""", unsafe_allow_html=True)
    with a2:
        st.markdown("""<div class="abt"><h4 style="color:#22C55E !important;">🧠 Artificial Neural Network</h4>
            <p><strong>MLP architecture:</strong> Input(6) → Dense(64, ReLU) → Dense(32, ReLU) → Output(4, Softmax). The fuzzy risk score is the <strong>6th input feature</strong>, creating a Neuro-Fuzzy hybrid. Trained on 2000 synthetic samples using <strong>Adam optimizer</strong> with early stopping. Achieves ~95% test accuracy.</p></div>""", unsafe_allow_html=True)
    st.markdown("""<div class="abt" style="margin-top:0.8rem;"><h4 style="color:#FBBF24 !important;">🛠️ Technology Stack</h4>
        <p><strong>Frontend:</strong> Streamlit &nbsp;•&nbsp; <strong>Fuzzy Logic:</strong> scikit-fuzzy &nbsp;•&nbsp;
        <strong>ANN:</strong> scikit-learn MLPClassifier &nbsp;•&nbsp; <strong>Visualization:</strong> Matplotlib &nbsp;•&nbsp; <strong>Data:</strong> NumPy</p></div>""", unsafe_allow_html=True)

st.markdown('<div class="foot">ICU Patient Risk Assessment System &nbsp;•&nbsp; Soft Computing Mini-Project &nbsp;•&nbsp; B.E. AIML</div>', unsafe_allow_html=True)
