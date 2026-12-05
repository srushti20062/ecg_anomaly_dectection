import io
import re
import json
import base64
import html
import wave
import zlib
from datetime import datetime
from urllib.parse import quote

import streamlit as st
import streamlit.components.v1 as components
import wfdb
import neurokit2 as nk
import numpy as np
import pandas as pd
import plotly.express as px
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(page_title="ECG Arrhythmia Classification", layout="wide")

# ----------------------------------------------------------------------------
# CONSTANTS
# ----------------------------------------------------------------------------
BEAT_CLASSES = {
    'N': 'Normal Beat (N)',
    'V': 'Premature Ventricular Contraction (PVC)',
    'A': 'Atrial Premature Beat (APB)',
    'L': 'Left Bundle Branch Block (LBBB)',
    'R': 'Right Bundle Branch Block (RBBB)'
}
LABEL_TO_CODE = {v: k for k, v in BEAT_CLASSES.items()}
NORMAL_LABEL = BEAT_CLASSES['N']
PVC_LABEL = BEAT_CLASSES['V']
APB_LABEL = BEAT_CLASSES['A']
LBBB_LABEL = BEAT_CLASSES['L']
RBBB_LABEL = BEAT_CLASSES['R']

COLOR_MAP = {
    'Normal Beat (N)': '#2ca02c',
    'Premature Ventricular Contraction (PVC)': '#d62728',
    'Atrial Premature Beat (APB)': '#ff7f0e',
    'Left Bundle Branch Block (LBBB)': '#9467bd',
    'Right Bundle Branch Block (RBBB)': '#8c564b'
}

FEATURE_NAMES = [
    "Pre-RR Interval (sec)",
    "Post-RR Interval (sec)",
    "R-Peak Amplitude (mV)",
    "QRS Peak-to-Peak Height (mV)",
    "Beat Waveform Energy (Std Dev)"
]

SEV_LABEL = {0: "NORMAL", 1: "MILD", 2: "MODERATE", 3: "HIGH"}
SEV_COLOR = {0: "#15803d", 1: "#b45309", 2: "#c2410c", 3: "#b91c1c"}
TRIAGE_TEXT = {
    0: "NORMAL ECG - NO ACTION REQUIRED",
    1: "BORDERLINE ECG - ROUTINE FOLLOW-UP ADVISED",
    2: "ABNORMAL ECG - CONSULT A DOCTOR SOON",
    3: "ABNORMAL ECG - PROMPT MEDICAL REVIEW ADVISED",
}


def render_html(s):
    """Render HTML in Streamlit (strips indentation so markdown does not treat it as code)."""
    st.markdown("\n".join(l.strip() for l in s.splitlines() if l.strip()), unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# AUDIO (beep per beat, like a bedside monitor)
# ----------------------------------------------------------------------------
def generate_ecg_audio(r_peaks, y_pred, total_samples, ecg_fs=360, audio_fs=22050):
    duration_sec = total_samples / ecg_fs
    n_audio_samples = int(duration_sec * audio_fs)
    audio = np.zeros(n_audio_samples, dtype=np.float32)

    for pk, label in zip(r_peaks, y_pred):
        t_sec = pk / ecg_fs
        start_idx = int(t_sec * audio_fs)
        if label == NORMAL_LABEL:
            beep_len = int(0.07 * audio_fs)
            t = np.linspace(0, 0.07, beep_len, endpoint=False)
            tone = 0.45 * np.sin(np.pi * t / 0.07) * np.sin(2 * np.pi * 1000 * t)
        else:
            beep_len = int(0.18 * audio_fs)
            t = np.linspace(0, 0.18, beep_len, endpoint=False)
            pulse = np.where((t < 0.07) | (t > 0.11), 1.0, 0.0)
            tone = 0.75 * pulse * np.sin(2 * np.pi * 600 * t)

        end_idx = min(start_idx + len(tone), n_audio_samples)
        if start_idx < n_audio_samples:
            audio[start_idx:end_idx] += tone[:end_idx - start_idx]

    pcm_data = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(audio_fs)
        wf.writeframes(pcm_data.tobytes())
    return buf.getvalue()


# ----------------------------------------------------------------------------
# SIGNAL PROCESSING / FEATURES
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading record from PhysioNet...")
def extract_mitbih_features(record_id, max_samples=None):
    fs = 360
    rec = wfdb.rdrecord(record_id, pn_dir='mitdb', sampto=max_samples)
    ann = wfdb.rdann(record_id, 'atr', pn_dir='mitdb', sampto=max_samples)
    cleaned_ecg = nk.ecg_clean(rec.p_signal[:, 0], sampling_rate=fs)
    valid_idx = [i for i, sym in enumerate(ann.symbol) if sym in BEAT_CLASSES]
    if len(valid_idx) >= 4:
        r_peaks = ann.sample[valid_idx]
        symbols = [ann.symbol[i] for i in valid_idx]
        features, labels, valid_peaks = [], [], []
        window = int(0.1 * fs)
        for i in range(1, len(r_peaks) - 1):
            pk = r_peaks[i]
            if pk - window < 0 or pk + window >= len(cleaned_ecg): continue
            beat_seg = cleaned_ecg[pk - window: pk + window]
            features.append([(r_peaks[i] - r_peaks[i - 1]) / fs, (r_peaks[i + 1] - r_peaks[i]) / fs, cleaned_ecg[pk], np.ptp(beat_seg), np.std(beat_seg)])
            labels.append(BEAT_CLASSES[symbols[i]])
            valid_peaks.append(pk)
        return cleaned_ecg, fs, np.array(valid_peaks), np.array(features), np.array(labels)
    else:
        _, valid_peaks, features = analyze_custom_signal(rec.p_signal[:, 0], fs=fs)
        return cleaned_ecg, fs, valid_peaks, features, None


def analyze_custom_signal(raw_signal, fs=360):
    cleaned_ecg = nk.ecg_clean(raw_signal, sampling_rate=fs)
    _, info = nk.ecg_peaks(cleaned_ecg, sampling_rate=fs)
    r_peaks = info["ECG_R_Peaks"]

    features, valid_peaks = [], []
    window = int(0.1 * fs)
    for i in range(1, len(r_peaks) - 1):
        pk = r_peaks[i]
        if pk - window < 0 or pk + window >= len(cleaned_ecg):
            continue
        pre_rr = (r_peaks[i] - r_peaks[i - 1]) / fs
        post_rr = (r_peaks[i + 1] - r_peaks[i]) / fs
        beat_seg = cleaned_ecg[pk - window: pk + window]
        features.append([pre_rr, post_rr, cleaned_ecg[pk], np.ptp(beat_seg), np.std(beat_seg)])
        valid_peaks.append(pk)

    return cleaned_ecg, np.array(valid_peaks), np.array(features)


def digitize_ecg_image(uploaded_img, duration_sec=10, target_fs=360):
    img = Image.open(uploaded_img).convert("L")
    img_arr = np.array(img, dtype=float)
    h, w = img_arr.shape
    if (h / float(w)) > 0.35:
        roi = img_arr[int(h * 0.36):int(h * 0.62), int(w * 0.10):int(w * 0.95)]
    else:
        roi = img_arr[int(h * 0.02):int(h * 0.98), int(w * 0.01):int(w * 0.99)]
    rh, rw = roi.shape
    inverted = np.clip(np.percentile(roi, 92) - roi, 0, None)
    trace_y = []
    for col in range(rw):
        col_vals = inverted[:, col]
        mx = np.max(col_vals)
        if mx > 15:
            y_indices = np.where(col_vals >= 0.80 * mx)
            trace_y.append(np.mean(y_indices))
        else:
            trace_y.append(trace_y[-1] if trace_y else rh / 2.0)

    raw_wave = (rh / 2.0) - np.array(trace_y)
    p98 = np.percentile(np.abs(raw_wave - np.median(raw_wave)), 98) + 1e-6
    raw_wave = ((raw_wave - np.median(raw_wave)) / p98) * 1.05
    return np.interp(np.linspace(0, 1, int(duration_sec * target_fs)), np.linspace(0, 1, len(raw_wave)), raw_wave)


# ----------------------------------------------------------------------------
# CLINICAL MEASUREMENTS + AUTOMATIC ASSESSMENT
# ----------------------------------------------------------------------------
def compute_measurements(r_peaks, fs):
    rr_all = np.diff(np.asarray(r_peaks)) / fs
    rr = rr_all[(rr_all > 0.25) & (rr_all < 3.5)]
    if len(rr) < 2:
        rr = rr_all
    m = dict(mean_hr=0, min_hr=0, max_hr=0, mean_rr_ms=0, sdnn_ms=0.0, rmssd_ms=0.0, max_rr_s=0.0, rr_cv=0.0)
    if len(rr) >= 2:
        inst = 60.0 / rr
        m["mean_hr"] = int(round(60.0 / np.mean(rr)))
        m["min_hr"] = int(round(inst.min()))
        m["max_hr"] = int(round(inst.max()))
        m["mean_rr_ms"] = int(round(np.mean(rr) * 1000))
        m["sdnn_ms"] = round(float(np.std(rr, ddof=1) * 1000), 1)
        m["rmssd_ms"] = round(float(np.sqrt(np.mean(np.diff(rr) ** 2)) * 1000), 1)
        m["rr_cv"] = float(np.std(rr, ddof=1) / np.mean(rr))
    if len(rr_all) > 0:
        m["max_rr_s"] = round(float(rr_all.max()), 2)
    return m


def _dedupe(seq):
    seen, out = set(), []
    for s in seq:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def build_clinical_assessment(meas, y_pred, conf_mean, source_kind):
    """Builds findings, rhythm statement, triage level and precautions
    automatically from the beats and measurements of THIS recording."""
    n = len(y_pred)
    hr = meas["mean_hr"]
    counts = {lbl: int(np.sum(y_pred == lbl)) for lbl in BEAT_CLASSES.values()}
    pvc, apb, lbbb, rbbb = counts[PVC_LABEL], counts[APB_LABEL], counts[LBBB_LABEL], counts[RBBB_LABEL]
    pct = lambda c: 100.0 * c / n if n else 0.0

    code_str = "".join(LABEL_TO_CODE.get(l, "N") for l in y_pred)
    v_runs = [len(m.group()) for m in re.finditer(r"V+", code_str)]
    a_runs = [len(m.group()) for m in re.finditer(r"A+", code_str)]
    couplets = sum(1 for r in v_runs if r == 2)
    long_v = max(v_runs) if v_runs else 0
    long_a = max(a_runs) if a_runs else 0
    bigeminy = ("VNVNVN" in code_str) or ("NVNVNV" in code_str)
    trigeminy = ("NNVNNVNNV" in code_str) or ("VNNVNNV" in code_str)

    findings = []

    def add(sev, title, detail, immediate=(), follow=(), life=(), warn=()):
        findings.append(dict(sev=sev, title=title, detail=detail, immediate=list(immediate),
                             follow=list(follow), life=list(life), warn=list(warn)))

    # ---- heart rate ----------------------------------------------------
    if hr > 0:
        if hr < 40:
            add(3, "Severe bradycardia", f"Mean ventricular rate {hr} BPM (normal 60-100 BPM).",
                immediate=["Arrange same-day medical evaluation - a very slow heart rate can reduce blood flow to the brain and heart.",
                           "Do not drive or operate machinery until a doctor has assessed you."],
                follow=["12-lead ECG, electrolytes and thyroid function (TSH); review all medicines (beta-blockers, calcium-channel blockers, digoxin)."],
                warn=["Fainting, near-fainting, confusion or marked weakness with a slow pulse."])
        elif hr < 50:
            add(2, "Bradycardia", f"Mean ventricular rate {hr} BPM (normal 60-100 BPM).",
                follow=["12-lead ECG, TSH and electrolyte tests; review any rate-lowering medication with your doctor.",
                        "Rate below 50 BPM is only normal for well-trained athletes without symptoms."],
                life=["Stand up slowly from sitting or lying; stay well hydrated."],
                warn=["Dizziness, near-fainting or unusual tiredness with a slow pulse."])
        elif hr < 60:
            add(1, "Borderline slow heart rate", f"Mean ventricular rate {hr} BPM (normal 60-100 BPM).",
                follow=["If you have no symptoms this may be normal (common in fit people and during sleep); mention it at your next checkup."],
                life=["Note any dizziness or tiredness in a symptom diary."])
        elif hr > 150:
            add(3, "Marked tachycardia", f"Mean ventricular rate {hr} BPM (normal 60-100 BPM).",
                immediate=["Sit or lie down and stop all activity; seek urgent medical assessment - a sustained rate this fast needs prompt evaluation.",
                           "Seek emergency care at once if there is chest pain, breathlessness or fainting."],
                follow=["12-lead ECG to identify the rhythm (e.g., supraventricular tachycardia); check TSH, hemoglobin and electrolytes."],
                life=["Avoid caffeine, nicotine, alcohol, energy drinks and decongestants."],
                warn=["Chest pain, severe breathlessness, fainting or a heartbeat that stays rapid at rest."])
        elif hr > 110:
            add(2, "Tachycardia", f"Mean ventricular rate {hr} BPM (normal 60-100 BPM).",
                follow=["Repeat the ECG after 10-15 minutes of rest; check TSH, hemoglobin and electrolytes; look for fever, dehydration, anemia or anxiety."],
                life=["Rest seated, breathe slowly, rehydrate gradually and avoid strenuous exertion until the rate settles.",
                      "Avoid caffeine, nicotine, alcohol and energy drinks."],
                warn=["Chest pain, breathlessness or fainting with a fast heartbeat."])
        elif hr > 100:
            add(1, "Borderline fast heart rate", f"Mean ventricular rate {hr} BPM (normal 60-100 BPM).",
                follow=["Repeat the ECG at complete rest; a slightly fast rate is often caused by activity, stress, caffeine or poor sleep."],
                life=["Rest for 10-15 minutes before re-checking; limit caffeine and nicotine."])

    # ---- long R-R interval / pause ------------------------------------
    if meas["max_rr_s"] >= 3.0:
        add(3, "Long pause", f"Longest R-R interval {meas['max_rr_s']} s (normal < 2.0 s).",
            immediate=["A pause of 3 seconds or more needs prompt medical review for sinus-node or AV-conduction problems."],
            follow=["24-48 h Holter monitoring and cardiology review; medication review."],
            warn=["Fainting or near-fainting episodes."])
    elif meas["max_rr_s"] >= 2.0:
        add(2, "Prolonged R-R interval", f"Longest R-R interval {meas['max_rr_s']} s (normal < 2.0 s).",
            follow=["Holter monitoring to check whether pauses recur; review medicines that slow the heart.",
                    "Note: in annotated datasets a long gap can also come from a skipped or unclassified beat."],
            warn=["Fainting or near-fainting episodes."])

    # ---- ventricular ectopy -------------------------------------------
    if pvc > 0:
        pp = pct(pvc)
        det = f"{pvc} PVC(s) in {n} beats - ectopic burden {pp:.1f}%."
        if long_v >= 3:
            add(3, "Run of consecutive PVCs", det + f" Longest run: {long_v} beats in a row (possible non-sustained ventricular tachycardia pattern).",
                immediate=["Arrange urgent same-day medical assessment - three or more consecutive ventricular beats must be evaluated by a doctor.",
                           "Avoid strenuous exercise and stimulants until you have been assessed."],
                follow=["Cardiology review, echocardiogram, 24-48 h Holter and blood tests (potassium, magnesium, thyroid)."],
                warn=["Fainting, racing heartbeat with dizziness, chest pain."])
        elif pp >= 20:
            add(3, "Very frequent PVCs", det + " A high burden can weaken the heart muscle over time.",
                immediate=["Book a prompt cardiology review (within days) rather than waiting for a routine visit.",
                           "Avoid heavy exertion until the heart has been evaluated."],
                follow=["Echocardiogram and 24-hour Holter to quantify PVC burden; check potassium, magnesium and thyroid function."],
                life=["Stop caffeine, nicotine, energy drinks and alcohol."],
                warn=["Chest pain, fainting, new breathlessness or swelling of the legs."])
        elif pp >= 10:
            add(2, "Frequent PVCs", det,
                follow=["Cardiology consultation with echocardiogram and 24-hour Holter to measure PVC burden.",
                        "Check potassium, magnesium and thyroid function."],
                life=["Limit caffeine, nicotine, alcohol and energy drinks.", "Sleep 7-8 hours and manage stress - both reduce premature beats."],
                warn=["Fainting, chest pain or sustained racing heartbeat."])
        else:
            add(1, "Occasional PVCs", det + " Isolated PVCs are common and often harmless in a structurally normal heart.",
                follow=["Mention these beats to your physician at the next routine visit; an echocardiogram may be advised if they persist or increase."],
                life=["Limit caffeine, nicotine, alcohol and energy drinks.", "Sleep 7-8 hours and practice stress reduction."])
        if couplets > 0:
            add(2, "PVC couplets", f"{couplets} pair(s) of back-to-back PVCs detected.",
                follow=["Holter monitoring and cardiology review to see whether couplets are becoming more frequent."])
        if bigeminy:
            add(2, "Ventricular bigeminy pattern", "Alternating normal and premature ventricular beats detected.",
                follow=["Cardiology review with Holter and echocardiogram; check electrolytes and review stimulant or medication triggers."])
        elif trigeminy:
            add(2, "Ventricular trigeminy pattern", "A premature ventricular beat after every two normal beats was detected.",
                follow=["Cardiology review with Holter and echocardiogram; check electrolytes."])

    # ---- atrial ectopy --------------------------------------------------
    if apb > 0:
        ap = pct(apb)
        det = f"{apb} atrial premature beat(s) in {n} beats - burden {ap:.1f}%."
        if long_a >= 3:
            add(2, "Run of atrial premature beats", det + f" Longest run: {long_a} beats (possible short atrial run / SVT).",
                follow=["12-lead ECG and 24-hour Holter to rule out supraventricular tachycardia or atrial fibrillation; check TSH."],
                life=["Avoid caffeine, nicotine, alcohol and energy drinks."],
                warn=["Sustained palpitations, dizziness or breathlessness."])
        elif ap >= 10:
            add(2, "Frequent atrial premature beats", det,
                follow=["Physician review with 24-hour Holter and echocardiogram; check TSH."],
                life=["Limit caffeine, nicotine and alcohol; manage stress and sleep."])
        else:
            add(1, "Occasional atrial premature beats", det + " Usually benign.",
                follow=["Mention at your next routine checkup; Holter monitoring if you feel palpitations."],
                life=["Limit caffeine, nicotine and alcohol; manage stress and sleep."])

    # ---- bundle branch block -------------------------------------------
    if lbbb > 0:
        lp = pct(lbbb)
        if lp >= 50:
            add(2, "Persistent left bundle branch block pattern", f"{lbbb} of {n} beats ({lp:.0f}%) show LBBB morphology.",
                follow=["Cardiology review with echocardiogram; compare with any previous ECG - LBBB that is NEW, or comes with chest pain or breathlessness, needs emergency evaluation."],
                warn=["New chest pain, breathlessness or fainting."])
        else:
            add(1, "Intermittent LBBB-type beats", f"{lbbb} of {n} beats ({lp:.0f}%) show LBBB morphology (possible rate-related or aberrant conduction).",
                follow=["Confirm on a standard 12-lead ECG; physician review."])
    if rbbb > 0:
        rp = pct(rbbb)
        if rp >= 50:
            add(2, "Persistent right bundle branch block pattern", f"{rbbb} of {n} beats ({rp:.0f}%) show RBBB morphology.",
                follow=["Compare with previous ECGs; echocardiogram if the finding is new or you have symptoms. RBBB is often benign in people without heart disease."])
        else:
            add(1, "Intermittent RBBB-type beats", f"{rbbb} of {n} beats ({rp:.0f}%) show RBBB morphology.",
                follow=["Confirm on a standard 12-lead ECG; physician review."])

    # ---- irregular rhythm not explained by ectopy ---------------------
    ectopy_pct = pct(pvc + apb)
    irregular = (n >= 8 and meas["rr_cv"] > 0.20 and ectopy_pct < 10)
    if irregular:
        add(2, "Irregular R-R intervals", f"R-R variability is high (coefficient of variation {meas['rr_cv'] * 100:.0f}%) without dominant ectopic beats. Atrial fibrillation cannot be excluded on a single-lead strip.",
            follow=["12-lead ECG and 24-48 h Holter or patch monitor to rule out atrial fibrillation; check TSH and blood pressure."],
            life=["Limit alcohol and caffeine; avoid smoking."],
            warn=["Sudden weakness, facial droop, speech difficulty or vision loss (possible stroke) - call emergency services at once."])

    # ---- data-quality notes --------------------------------------------
    notes = []
    if source_kind == "image":
        notes.append("Waveform was digitized from an image: timing and amplitude are approximate, so reliability is lower than with a digital recording.")
    if source_kind == "csv":
        notes.append("Sampling rate was taken from the value entered in the sidebar; a wrong value changes every interval.")
    if n < 10:
        notes.append(f"Only {n} beats were analysed. A recording of 30 seconds or longer is more reliable.")
    if conf_mean < 70:
        notes.append(f"Average classifier confidence is low ({conf_mean:.0f}%); treat classifications as uncertain.")

    if not findings:
        add(0, "Normal sinus rhythm pattern",
            f"Rate {hr} BPM, all {n} analysed beats classified as normal, no pauses and no abnormal rhythm patterns detected.",
            life=["Keep up regular exercise (about 150 minutes of moderate activity per week).",
                  "Follow a balanced, heart-healthy diet low in excess salt and trans fats.",
                  "Continue annual health checkups and periodic blood-pressure monitoring."])

    sev = max(f["sev"] for f in findings)

    # ---- rhythm statements (machine style) ----------------------------
    statements = []
    if irregular:
        statements.append("IRREGULAR RHYTHM")
    elif hr and hr < 60:
        statements.append("SINUS BRADYCARDIA")
    elif hr > 100:
        statements.append("SINUS TACHYCARDIA")
    else:
        statements.append("NORMAL SINUS RHYTHM")
    if pvc:
        statements.append(("FREQUENT" if pct(pvc) >= 10 else "OCCASIONAL") + " PREMATURE VENTRICULAR COMPLEXES")
    if bigeminy:
        statements.append("VENTRICULAR BIGEMINY")
    if trigeminy:
        statements.append("VENTRICULAR TRIGEMINY")
    if long_v >= 3:
        statements.append("RUN OF >=3 CONSECUTIVE VENTRICULAR BEATS")
    if apb:
        statements.append(("FREQUENT" if pct(apb) >= 10 else "OCCASIONAL") + " PREMATURE ATRIAL COMPLEXES")
    if lbbb and pct(lbbb) >= 50:
        statements.append("LEFT BUNDLE BRANCH BLOCK PATTERN")
    if rbbb and pct(rbbb) >= 50:
        statements.append("RIGHT BUNDLE BRANCH BLOCK PATTERN")
    if meas["max_rr_s"] >= 2.0:
        statements.append(f"PAUSE DETECTED ({meas['max_rr_s']} s)")
    if sev == 0:
        statements.append("NO ECTOPIC BEATS DETECTED")

    # ---- precaution groups --------------------------------------------
    immediate, follow, life, warn = [], [], [], []
    for f in sorted(findings, key=lambda x: -x["sev"]):
        immediate += f["immediate"]
        follow += f["follow"]
        life += f["life"]
        warn += f["warn"]
    if sev >= 1:
        follow.insert(0, "Share this report with a physician - a standard 12-lead ECG is needed to confirm any finding on this screen.")
        life += ["Keep a symptom diary (time, activity, palpitations, dizziness) to show your doctor.",
                 "Avoid smoking and limit alcohol."]
        warn.append("Chest pain or pressure, severe shortness of breath, fainting, or palpitations that do not settle - go to the nearest emergency department or call your local emergency number.")
    if sev >= 1 and (source_kind == "image" or n < 10 or conf_mean < 70):
        follow.append("Repeat the recording from a direct digital ECG export (or a longer strip) to confirm these results.")
    follow.append("This is an automated screening aid only; final diagnosis must be made by a qualified physician.")

    return dict(sev=sev, triage=TRIAGE_TEXT[sev], color=SEV_COLOR[sev], statements=statements,
                overall=("NORMAL ECG" if sev == 0 else "BORDERLINE ECG" if sev == 1 else "ABNORMAL ECG"),
                findings=sorted(findings, key=lambda x: -x["sev"]),
                immediate=_dedupe(immediate), follow=_dedupe(follow), life=_dedupe(life), warn=_dedupe(warn),
                notes=notes, counts=counts, pvc_pct=pct(pvc), abn_pct=pct(n - counts[NORMAL_LABEL]))


def measurement_rows(meas, n, abn):
    return [
        ("Ventricular rate (mean)", f"{meas['mean_hr']} BPM", "60 - 100 BPM"),
        ("Heart-rate range (min / max)", f"{meas['min_hr']} / {meas['max_hr']} BPM", "-"),
        ("Mean R-R interval", f"{meas['mean_rr_ms']} ms", "600 - 1000 ms"),
        ("SDNN (R-R variability)", f"{meas['sdnn_ms']} ms", "-"),
        ("RMSSD (beat-to-beat variability)", f"{meas['rmssd_ms']} ms", "-"),
        ("Longest R-R interval", f"{meas['max_rr_s']} s", "< 2.0 s"),
        ("Beats analysed", f"{n}", "-"),
        ("Abnormal beats", f"{abn} ({(100.0 * abn / n if n else 0):.1f}%)", "0%"),
    ]


# ----------------------------------------------------------------------------
# EXPORT BUILDERS (CSV + printable report)
# ----------------------------------------------------------------------------
def build_beat_table(r_peaks, y_pred, X_patient, proba, fs, y_true=None):
    pre = np.clip(X_patient[:, 0], 1e-3, None)
    df = pd.DataFrame({
        "Beat_No": np.arange(1, len(y_pred) + 1),
        "Time_s": np.round(np.asarray(r_peaks) / fs, 3),
        "Pre_RR_s": np.round(X_patient[:, 0], 3),
        "Post_RR_s": np.round(X_patient[:, 1], 3),
        "Inst_HR_bpm": np.round(60.0 / pre, 0).astype(int),
        "R_Amplitude_mV": np.round(X_patient[:, 2], 3),
        "QRS_PeakToPeak_mV": np.round(X_patient[:, 3], 3),
        "Waveform_StdDev": np.round(X_patient[:, 4], 4),
        "Beat_Code": [LABEL_TO_CODE.get(l, "?") for l in y_pred],
        "Predicted_Class": y_pred,
        "Confidence_pct": np.round(proba.max(axis=1) * 100, 1),
        "Flag": np.where(y_pred == NORMAL_LABEL, "NORMAL", "ABNORMAL"),
    })
    if y_true is not None:
        df["Ground_Truth_Annotation"] = y_true
        df["Match"] = np.where(np.asarray(y_true) == y_pred, "YES", "NO")
    return df


def build_summary_df(rid, hospital, patient, source_label, ts, meas, assess, n, abn):
    rows = []

    def row(sec, p, v):
        rows.append({"Section": sec, "Parameter": p, "Value": v})

    row("Report", "Report ID", rid)
    row("Report", "Hospital / Clinic", hospital)
    row("Report", "Generated", ts)
    row("Report", "Signal source", source_label)
    for k, v in patient.items():
        row("Patient", k, v)
    for name, val, ref in measurement_rows(meas, n, abn):
        row("Measurements", name, f"{val} (ref {ref})")
    row("Interpretation", "Overall", assess["overall"])
    row("Interpretation", "Triage", assess["triage"])
    for s in assess["statements"]:
        row("Interpretation", "Statement", s)
    for f in assess["findings"]:
        row(f"Finding ({SEV_LABEL[f['sev']]})", f["title"], f["detail"])
    for s in assess["immediate"]:
        row("Immediate precaution", "-", s)
    for s in assess["follow"]:
        row("Follow-up and tests", "-", s)
    for s in assess["life"]:
        row("Lifestyle and self-care", "-", s)
    for s in assess["warn"]:
        row("Seek emergency care if", "-", s)
    for s in assess["notes"]:
        row("Data-quality note", "-", s)
    return pd.DataFrame(rows)


def build_strip_svg(cleaned_ecg, r_peaks, y_pred, fs, seg_sec=10, W=1000, H=240):
    n_seg = int(min(len(cleaned_ecg), seg_sec * fs))
    sig = np.asarray(cleaned_ecg[:n_seg], dtype=float)
    seg_dur = n_seg / fs
    step = max(1, n_seg // 1500)
    xs = np.arange(0, n_seg, step)
    ymin, ymax = float(np.min(sig)) - 0.1, float(np.max(sig)) + 0.15
    if ymax - ymin < 1e-6:
        ymax = ymin + 1.0
    sx = lambda t: t / seg_dur * W
    sy = lambda v: H - (v - ymin) / (ymax - ymin) * H
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="100%" style="background:#fff7f7;border:1px solid #e5a3a3;">']
    for k in range(int(seg_dur / 0.04) + 1):
        x = sx(k * 0.04)
        major = (k % 5 == 0)
        p.append(f'<line x1="{x:.1f}" y1="0" x2="{x:.1f}" y2="{H}" stroke="{"#f19999" if major else "#f8d0d0"}" stroke-width="{0.9 if major else 0.4}"/>')
    for k in range(0, 21):
        y = k * H / 20.0
        major = (k % 5 == 0)
        p.append(f'<line x1="0" y1="{y:.1f}" x2="{W}" y2="{y:.1f}" stroke="{"#f19999" if major else "#f8d0d0"}" stroke-width="{0.9 if major else 0.4}"/>')
    pts = " ".join(f"{sx(x / fs):.1f},{sy(sig[x]):.1f}" for x in xs)
    p.append(f'<polyline points="{pts}" fill="none" stroke="#111827" stroke-width="1.3"/>')
    for pk, lbl in zip(r_peaks, y_pred):
        if pk < n_seg:
            code = LABEL_TO_CODE.get(lbl, "?")
            col = "#15803d" if lbl == NORMAL_LABEL else "#dc2626"
            p.append(f'<text x="{sx(pk / fs):.1f}" y="{max(12, sy(cleaned_ecg[pk]) - 8):.1f}" font-size="12" font-weight="bold" fill="{col}" text-anchor="middle">{code}</text>')
    p.append(f'<text x="6" y="{H - 6}" font-size="10" fill="#6b7280">First {seg_dur:.0f} s | grid: 0.04 s / 0.20 s</text>')
    p.append("</svg>")
    return "".join(p)


REPORT_CSS = """
body{font-family:Arial,Helvetica,sans-serif;color:#0f172a;margin:24px;max-width:1000px;}
.hdr{background:#0f3d6e;color:#fff;padding:14px 20px;border-radius:6px;}
.hdr h1{margin:0;font-size:22px;letter-spacing:1px;} .hdr h2{margin:4px 0 0 0;font-size:13px;font-weight:normal;}
h3{margin:22px 0 6px 0;border-bottom:2px solid #0f3d6e;padding-bottom:3px;color:#0f3d6e;font-size:15px;}
table{border-collapse:collapse;width:100%;font-size:13px;} td,th{border:1px solid #cbd5e1;padding:5px 8px;text-align:left;vertical-align:top;}
th{background:#e2e8f0;} .t td{font-size:12px;}
.tri{color:#fff;padding:10px 16px;border-radius:6px;font-weight:bold;font-size:16px;margin-top:14px;}
.interp{font-family:Courier New,monospace;background:#f8fafc;border:1px solid #cbd5e1;padding:10px 14px;font-size:13px;}
.warn{background:#fef2f2;border:1px solid #fca5a5;padding:8px 14px;}
.foot{margin-top:26px;font-size:11px;color:#475569;} .sig{margin-top:30px;display:flex;justify-content:space-between;font-size:13px;}
@media print{body{margin:8mm;}}
"""


def build_report_html(rid, hospital, patient, source_label, ts, meas, assess, counts_df, abn_df, svg, model_acc, n, abn):
    e = html.escape
    li = lambda items: "".join(f"<li>{e(i)}</li>" for i in items) or "<li>None</li>"
    pt = "".join(f"<tr><th>{e(k)}</th><td>{e(str(v))}</td></tr>" for k, v in patient.items())
    ms = "".join(f"<tr><td>{e(a)}</td><td><b>{e(b)}</b></td><td>{e(c)}</td></tr>" for a, b, c in measurement_rows(meas, n, abn))
    fd = "".join(f"<tr><td style='color:{SEV_COLOR[f['sev']]};font-weight:bold'>{SEV_LABEL[f['sev']]}</td><td>{e(f['title'])}</td><td>{e(f['detail'])}</td></tr>" for f in assess["findings"])
    imm = f"<h3>Immediate Precautions</h3><div class='warn'><ul>{li(assess['immediate'])}</ul></div>" if assess["immediate"] else ""
    notes = f"<h3>Data-Quality Notes</h3><ul>{li(assess['notes'])}</ul>" if assess["notes"] else ""
    abn_html = abn_df.head(60).to_html(index=False, border=0, classes="t") if len(abn_df) else "<p>No abnormal beats detected.</p>"
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>ECG Report {e(rid)}</title><style>{REPORT_CSS}</style></head><body>
<div class="hdr"><h1>{e(hospital.upper())}</h1><h2>Department of Cardiac Diagnostics - Automated ECG Analysis Report</h2></div>
<h3>Patient &amp; Study Details</h3>
<table><tr><th>Report ID</th><td>{e(rid)}</td><th>Generated</th><td>{e(ts)}</td></tr><tr><th>Signal source</th><td colspan="3">{e(source_label)}</td></tr></table>
<table style="margin-top:6px">{pt}</table>
<div class="tri" style="background:{assess['color']}">{e(assess['triage'])}</div>
<h3>Rhythm Strip</h3>{svg}
<h3>Measurements</h3><table><tr><th>Parameter</th><th>Value</th><th>Reference</th></tr>{ms}</table>
<h3>Machine Interpretation</h3><div class="interp">{"<br>".join(e(s) for s in assess['statements'])}<br><b>OVERALL: {e(assess['overall'])}</b><br>*** AUTOMATED INTERPRETATION - UNCONFIRMED - REQUIRES PHYSICIAN REVIEW ***</div>
<h3>Findings</h3><table><tr><th>Severity</th><th>Finding</th><th>Detail</th></tr>{fd}</table>
{imm}
<h3>Follow-up &amp; Tests</h3><ul>{li(assess['follow'])}</ul>
<h3>Lifestyle &amp; Self-care</h3><ul>{li(assess['life'])}</ul>
<h3>Seek Emergency Care If</h3><ul>{li(assess['warn'])}</ul>
{notes}
<h3>Beat Classification Summary</h3>{counts_df.to_html(index=False, border=0, classes="t")}
<h3>Abnormal Beat Log (first 60)</h3>{abn_html}
<div class="sig"><div>Technician: ______________________</div><div>Reviewing physician: ______________________</div></div>
<div class="foot">Classifier: Random Forest trained on MIT-BIH Arrhythmia Database records; validation accuracy {model_acc * 100:.1f}%. This report is generated by an automated screening tool for educational and decision-support use. It is not a medical diagnosis and does not replace a 12-lead ECG or evaluation by a qualified doctor.</div>
</body></html>"""


# ----------------------------------------------------------------------------
# MODEL
# ----------------------------------------------------------------------------
STANDBY_MONITOR_HTML = """
<meta charset="utf-8">
<div style="background:#0f172a;border:1px solid #334155;border-radius:10px;padding:14px;font-family:sans-serif;color:#f8fafc;">
  <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px;">
    <span style="font-family:monospace;color:#94a3b8;">0.00s / 0.00s</span>
    <div style="text-align:center;"><span style="font-size:11px;color:#94a3b8;">HR</span> <span style="font-size:30px;font-weight:bold;font-family:monospace;color:#f87171;">0</span> <span style="font-size:11px;color:#94a3b8;">BPM</span></div>
    <span id="badge" style="padding:5px 12px;border-radius:16px;font-size:13px;font-weight:bold;background:#7f1d1d;color:#fca5a5;">&#9888; __STATUS__</span>
  </div>
  <div style="font-size:11px;color:#64748b;margin-bottom:8px;">LEAD: CH-1 &nbsp;|&nbsp; SAMPLING: -- Hz &nbsp;|&nbsp; GRID: 0.04 s / 0.20 s &nbsp;|&nbsp; SOURCE: NONE</div>
  <canvas id="cv" style="width:100%;height:350px;display:block;background:#020617;border-radius:8px;"></canvas>
</div>
<script>
  const cv=document.getElementById("cv"),ctx=cv.getContext("2d"),badge=document.getElementById("badge");
  function fit(){const r=cv.getBoundingClientRect();cv.width=r.width*devicePixelRatio;cv.height=r.height*devicePixelRatio;ctx.setTransform(devicePixelRatio,0,0,devicePixelRatio,0,0);}
  fit(); window.onresize=fit;
  let x=0,last=null,tick=0;
  function frame(now){
    if(last===null)last=now;
    const dt=Math.min(0.1,(now-last)/1000);last=now;tick+=dt;
    const w=cv.getBoundingClientRect().width,h=cv.getBoundingClientRect().height,mid=h/2;
    x+=dt*240;if(x>w)x=0;
    ctx.clearRect(0,0,w,h);
    ctx.lineWidth=0.5;ctx.strokeStyle="rgba(239,68,68,0.10)";
    for(let gx=0;gx<=w;gx+=10){ctx.beginPath();ctx.moveTo(gx,0);ctx.lineTo(gx,h);ctx.stroke();}
    for(let gy=0;gy<=h;gy+=10){ctx.beginPath();ctx.moveTo(0,gy);ctx.lineTo(w,gy);ctx.stroke();}
    ctx.lineWidth=0.8;ctx.strokeStyle="rgba(239,68,68,0.25)";
    for(let gx=0;gx<=w;gx+=50){ctx.beginPath();ctx.moveTo(gx,0);ctx.lineTo(gx,h);ctx.stroke();}
    for(let gy=0;gy<=h;gy+=50){ctx.beginPath();ctx.moveTo(0,gy);ctx.lineTo(w,gy);ctx.stroke();}
    ctx.lineWidth=2;ctx.strokeStyle="#38bdf8";
    ctx.beginPath();ctx.moveTo(0,mid);ctx.lineTo(x,mid);ctx.stroke();
    const gap=45;
    if(x+gap<w){ctx.strokeStyle="rgba(56,189,248,0.35)";ctx.beginPath();ctx.moveTo(x+gap,mid);ctx.lineTo(w,mid);ctx.stroke();}
    ctx.save();ctx.fillStyle="#e0f2fe";ctx.shadowColor="#38bdf8";ctx.shadowBlur=12;ctx.beginPath();ctx.arc(x,mid,4,0,6.28);ctx.fill();ctx.restore();
    badge.style.opacity=(Math.floor(tick*1.5)%2===0)?"1":"0.45";
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
</script>
"""


PATIENT_TRIAGE = {
    0: "Your heart rhythm looks normal.",
    1: "Your ECG is mostly normal, with minor findings. A routine check-up with your doctor is advised.",
    2: "Your ECG has some findings that need a doctor's attention. Please see a doctor soon.",
    3: "Your ECG has findings that need prompt medical attention. Please contact a doctor today.",
}


def plain_language(title):
    """Turns a technical finding title into simple words for the patient."""
    t = title.lower()
    rules = [
        ("severe bradycardia", "Your heart is beating much slower than normal."),
        ("borderline slow", "Your heart rate is slightly slow. This is often normal in fit people or during rest."),
        ("bradycardia", "Your heart is beating slower than normal."),
        ("marked tachycardia", "Your heart is beating very fast."),
        ("borderline fast", "Your heart rate is slightly fast. Activity, stress, caffeine or poor sleep often cause this."),
        ("tachycardia", "Your heart is beating faster than normal."),
        ("long pause", "There was a long gap between two heartbeats."),
        ("prolonged r-r", "There was a slightly long gap between two heartbeats."),
        ("run of consecutive pvcs", "Several early beats from the lower chambers of the heart came one right after another. This needs a doctor's attention."),
        ("pvc couplets", "Early beats from the lower chambers of the heart sometimes came in pairs."),
        ("very frequent pvcs", "Early beats from the lower chambers of the heart (PVCs) happened very often. A doctor should check this soon."),
        ("frequent pvcs", "Early beats from the lower chambers of the heart (PVCs) happened often. A doctor should check how heavy this is."),
        ("pvcs", "A few heartbeats came earlier than expected from the lower chambers of the heart (PVCs). These are common and often harmless."),
        ("bigeminy", "Every second heartbeat was an early beat."),
        ("trigeminy", "Every third heartbeat was an early beat."),
        ("run of atrial", "Several early beats from the upper chambers of the heart came in a row."),
        ("atrial premature", "Some heartbeats came early from the upper chambers of the heart. These are usually harmless."),
        ("left bundle", "The electrical signal travels through the left side of your heart in a different way than usual (left bundle branch block pattern)."),
        ("lbbb", "Some beats show a different electrical pathway on the left side of the heart."),
        ("right bundle", "The electrical signal travels through the right side of your heart in a different way than usual (right bundle branch block pattern). This is often harmless."),
        ("rbbb", "Some beats show a different electrical pathway on the right side of the heart."),
        ("irregular r-r", "Your heartbeat timing was uneven. A doctor may want to monitor you for longer to find the cause."),
        ("normal sinus", "Your heart rhythm and rate look normal."),
    ]
    for key, text in rules:
        if key in t:
            return text
    return title


PATIENT_CSS = """
.big{font-size:19px;font-weight:bold;color:#fff;padding:14px 18px;border-radius:8px;margin:14px 0;}
.hrbox{font-size:15px;margin:8px 0;} .hrbox b{font-size:28px;}
.sm{color:#64748b;font-size:12px;} li{margin-bottom:6px;font-size:14px;line-height:1.45;}
.remarks{background:#f8fafc;border:1px solid #cbd5e1;padding:10px 14px;min-height:50px;font-size:14px;}
.red{background:#fef2f2;border:1px solid #fca5a5;padding:6px 14px;}
"""


def build_patient_report_html(rid, hospital, patient, ts, meas, assess, svg, physician, remarks):
    e = html.escape
    li = lambda items: "".join(f"<li>{e(i)}</li>" for i in items) or "<li>None</li>"
    pt = "".join(f"<tr><th>{e(k)}</th><td>{e(str(v))}</td></tr>" for k, v in patient.items())
    found = "".join(f"<li>{e(plain_language(f['title']))} <span class='sm'>({e(f['detail'])})</span></li>" for f in assess["findings"])
    do_list = assess["immediate"] + assess["follow"] + assess["life"]
    hr = meas["mean_hr"]
    hr_txt = "within the normal range (60-100)" if 60 <= hr <= 100 else ("below the normal range (60-100)" if hr < 60 else "above the normal range (60-100)")
    if physician.strip():
        reviewed = f"Reviewed by: <b>{e(physician.strip())}</b>"
    else:
        reviewed = "This report has not yet been reviewed by a doctor. Please show it to your doctor."
    rem = e(remarks.strip()) if remarks.strip() else "&nbsp;"
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Your ECG Report {e(rid)}</title><style>{REPORT_CSS}{PATIENT_CSS}</style></head><body>
<div class="hdr"><h1>{e(hospital.upper())}</h1><h2>Your ECG Report - Patient Copy</h2></div>
<table style="margin-top:12px"><tr><th>Report ID</th><td>{e(rid)}</td><th>Date</th><td>{e(ts)}</td></tr></table>
<table style="margin-top:6px">{pt}</table>
<div class="big" style="background:{assess['color']}">{e(PATIENT_TRIAGE[assess['sev']])}</div>
<div class="hrbox">Your average heart rate was <b>{hr}</b> beats per minute, {hr_txt}.</div>
<h3>Your Heart Tracing (first 10 seconds)</h3>{svg}
<p class="sm">Green letter N = normal beat. Red letters mark beats the computer flagged (V = early beat from lower chambers, A = early beat from upper chambers, L / R = bundle branch pattern).</p>
<h3>What We Found</h3><ul>{found}</ul>
<h3>What You Should Do</h3><ul>{li(do_list)}</ul>
<h3>Get Emergency Help Right Away If</h3><div class="red"><ul>{li(assess['warn'] or ['You have new chest pain, fainting or severe breathlessness.'])}</ul></div>
<h3>Doctor's Remarks</h3><div class="remarks">{rem}</div>
<div class="sig"><div>{reviewed}</div><div>Signature: ______________________</div></div>
<div class="foot">This report was prepared with an automated ECG screening tool. It is not a final diagnosis and does not replace a 12-lead ECG or a check-up by a qualified doctor. Please keep this report and show it at your next medical visit.</div>
</body></html>"""


@st.cache_resource
def train_arrhythmia_model():
    train_records = ["100", "106", "118", "119", "200", "208"]
    X_all, y_all = [], []
    for rec_id in train_records:
        _, _, _, X, y = extract_mitbih_features(rec_id, max_samples=360 * 180)
        X_all.append(X)
        y_all.append(y)
    X_all = np.vstack(X_all)
    y_all = np.concatenate(y_all)
    X_train, X_test, y_train, y_test = train_test_split(X_all, y_all, test_size=0.2, random_state=42, stratify=y_all)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    y_test_pred = clf.predict(X_test)
    return clf, accuracy_score(y_test, y_test_pred), y_test, y_test_pred


model, model_acc, y_test, y_test_pred = train_arrhythmia_model()

# ----------------------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------------------
st.sidebar.header("Patient ID (required to start)")
p_id = st.sidebar.text_input("Enter Patient ID / MRN:", "", help="Monitoring starts only after a Patient ID is entered.")
patient_ready = bool(p_id.strip())

st.sidebar.header("1. Choose ECG Input Source")
input_mode = st.sidebar.radio("Select Data Source:", ["MIT-BIH Online Dataset", "Offline CSV File Upload", "ECG Graph Image Upload"])
st.sidebar.success(f"Model Validation Accuracy: **{model_acc * 100:.1f}%**")


@st.cache_data
def generate_demo_csv():
    rec = wfdb.rdrecord("106", pn_dir='mitdb', sampto=360 * 20)
    return pd.DataFrame({"ECG_mV": rec.p_signal[:, 0]}).to_csv(index=False).encode("utf-8")


st.sidebar.download_button("Download Sample Offline CSV (Record 106)", data=generate_demo_csv(), file_name="sample_ecg_record_106.csv", mime="text/csv")

st.sidebar.header("2. Patient Details")
hospital_name = st.sidebar.text_input("Hospital / Clinic name:", "General Hospital")
p_name = st.sidebar.text_input("Patient name:", "")
p_age = st.sidebar.number_input("Age (years):", min_value=0, max_value=120, value=45)
p_sex = st.sidebar.selectbox("Sex:", ["Not specified", "Male", "Female", "Other"])
p_doc = st.sidebar.text_input("Referring physician:", "")
p_email = st.sidebar.text_input("Patient email (optional):", "")
reviewer = st.sidebar.text_input("Reviewing physician (shown on patient copy):", "")
remarks = st.sidebar.text_area("Doctor's remarks for the patient (optional):", "")

patient = {
    "Patient name": p_name.strip() or "Not provided",
    "Patient ID / MRN": p_id.strip() or "Not provided",
    "Age / Sex": f"{p_age} yrs / {p_sex}",
    "Referring physician": p_doc.strip() or "Not provided",
}

if "report_base" not in st.session_state:
    st.session_state.report_base = datetime.now().strftime("%Y%m%d-%H%M%S")

# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
tab1, tab2 = st.tabs(["Live ECG Monitor", "Model Evaluation (Report & Viva)"])

with tab1:
    render_html(f"""
    <div style="background:linear-gradient(90deg,#0f3d6e,#1e6bb8);color:#fff;padding:14px 22px;border-radius:10px;margin-bottom:10px;">
      <div style="font-size:24px;font-weight:bold;letter-spacing:1px;">&#9829; {html.escape(hospital_name.upper())}</div>
      <div style="font-size:13px;opacity:0.9;">Department of Cardiac Diagnostics &nbsp;|&nbsp; ECG Monitoring &amp; Arrhythmia Analysis Unit</div>
    </div>
    """)

    if not patient_ready:
        st.warning("Monitor on STANDBY. Enter the Patient ID in the sidebar to start the ECG analysis.")

    fs = 360
    cleaned_ecg, r_peaks, X_patient, y_true = None, None, None, None
    data_ready = False
    source_label, source_kind = "", "mitbih"

    if input_mode == "MIT-BIH Online Dataset":
        selected_record = st.sidebar.selectbox("Select Patient Record:", ["100","101","102","103","104","105","106","107","108","109","111","112","113","114","115","116","117","118","119","121","122","123","124","200","201","202","203","205","207","208","209","210","212","213","214","215","217","219","220","221","222","223","228","230","231","232","233","234"])
        duration_sec = st.sidebar.slider("Signal Duration (seconds):", 10, 60, 25)
        if patient_ready:
            cleaned_ecg, fs, r_peaks, X_patient, y_true = extract_mitbih_features(selected_record, max_samples=duration_sec * 360)
            source_label = f"MIT-BIH Arrhythmia Database - Record {selected_record} ({duration_sec} s)"
            source_kind = "mitbih"
            data_ready = True

    elif "CSV" in input_mode:
        uploaded_csv = st.file_uploader("Upload ECG CSV File:", type=["csv"])
        fs = int(st.sidebar.number_input("Sampling Rate (Hz):", min_value=100, max_value=1000, value=360))
        if uploaded_csv is not None and patient_ready:
            df_csv = pd.read_csv(uploaded_csv)
            numeric_cols = df_csv.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols:
                ecg_col = st.sidebar.selectbox("Select ECG Signal Column:", numeric_cols)
                cleaned_ecg, r_peaks, X_patient = analyze_custom_signal(df_csv[ecg_col].dropna().values, fs=fs)
                source_label = f"Offline CSV - {uploaded_csv.name} (column {ecg_col}, {fs} Hz)"
                source_kind = "csv"
                data_ready = True
            else:
                st.error("No numeric columns were found in this CSV file.")
        elif patient_ready:
            st.info("Upload a CSV file above (or click Download Sample Offline CSV in the sidebar).")

    elif "Image" in input_mode:
        uploaded_img = st.file_uploader("Upload ECG Strip Image (PNG/JPG):", type=["png", "jpg", "jpeg"])
        img_duration = st.sidebar.slider("Estimated Strip Duration (seconds):", 5, 30, 10)
        if uploaded_img is not None and patient_ready:
            st.image(uploaded_img, caption="Uploaded ECG Strip Image", use_container_width=True)
            raw_sig = digitize_ecg_image(uploaded_img, duration_sec=img_duration, target_fs=fs)
            cleaned_ecg, r_peaks, X_patient = analyze_custom_signal(raw_sig, fs=fs)
            source_label = f"ECG image - {uploaded_img.name} (digitized, {img_duration} s assumed)"
            source_kind = "image"
            data_ready = True
        elif patient_ready:
            st.info("Upload a clear ECG graph image (PNG/JPG) above to digitize and detect arrhythmias.")

    if not data_ready:
        status_txt = "NO PATIENT - ENTER ID" if not patient_ready else "WAITING FOR SIGNAL"
        render_html(f"""
        <div style="background:#475569;color:#fff;padding:12px 20px;border-radius:8px;font-size:18px;font-weight:bold;letter-spacing:0.5px;margin-bottom:10px;">
          STANDBY: {status_txt} - NO ECG DATA BEING ANALYSED
        </div>
        """)
        z1, z2, z3, z4 = st.columns(4)
        z1.metric("Average Heart Rate", "0 BPM")
        z2.metric("Normal Beats (N)", "0 beats")
        z3.metric("Abnormal Beats", "0 beats")
        z4.metric("Classifier Accuracy", f"{model_acc * 100:.1f}%")

        components.html(STANDBY_MONITOR_HTML.replace("__STATUS__", status_txt), height=450)

        st.subheader("Measurements")
        zm = st.columns(5)
        for col, (lab, val) in zip(zm, [("Ventricular Rate", "0 BPM"), ("Mean R-R", "0 ms"), ("SDNN", "0 ms"), ("RMSSD", "0 ms"), ("Longest R-R", "0 s")]):
            col.metric(lab, val)
        zk = st.columns(5)
        for col, (lab, val) in zip(zk, [("Beats Analysed", "0"), ("HR Range", "0 - 0"), ("Ectopic Burden", "0.0%"), ("PVC Burden", "0.0%"), ("Avg Confidence", "0%")]):
            col.metric(lab, val)

        st.subheader("Machine Interpretation")
        render_html("""
        <div style="background:#f8fafc;border:1px solid #cbd5e1;border-left:8px solid #475569;padding:12px 18px;font-family:'Courier New',monospace;color:#0f172a;font-size:15px;border-radius:6px;">
          NO SIGNAL ACQUIRED<br>
          <b>OVERALL: AWAITING PATIENT</b><br>
          <span style="font-size:12px;color:#475569;">*** NO ANALYSIS PERFORMED ***</span>
        </div>
        """)

    if data_ready and (X_patient is None or len(X_patient) < 3):
        st.warning("Not enough clean heartbeats were detected to analyse this recording (at least 3 are needed). Try a longer or cleaner signal.")

    if data_ready and X_patient is not None and len(X_patient) >= 3:
        # ---------------- analysis ----------------
        y_pred = model.predict(X_patient)
        proba = model.predict_proba(X_patient)
        conf_mean = float(np.mean(proba.max(axis=1)) * 100)
        n_beats = len(y_pred)
        meas = compute_measurements(r_peaks, fs)
        anomalies_mask = y_pred != NORMAL_LABEL
        anomaly_count = int(np.sum(anomalies_mask))
        normal_count = n_beats - anomaly_count
        assess = build_clinical_assessment(meas, y_pred, conf_mean, source_kind)
        avg_hr = meas["mean_hr"]

        ts = datetime.now().strftime("%d-%b-%Y %H:%M:%S")
        rid = f"ECG-{st.session_state.report_base}-{zlib.crc32(source_label.encode()) % 10000:04d}"

        # ---------------- patient strip ----------------
        e = html.escape
        render_html(f"""
        <div style="background:#f1f5f9;border:1px solid #cbd5e1;border-radius:8px;padding:10px 16px;color:#0f172a;font-size:14px;margin-bottom:8px;">
          <b>Patient:</b> {e(patient['Patient name'])} &nbsp;|&nbsp; <b>ID:</b> {e(patient['Patient ID / MRN'])} &nbsp;|&nbsp; <b>Age/Sex:</b> {e(patient['Age / Sex'])} &nbsp;|&nbsp; <b>Ref. physician:</b> {e(patient['Referring physician'])}<br>
          <b>Report ID:</b> {e(rid)} &nbsp;|&nbsp; <b>Recorded/Analysed:</b> {e(ts)} &nbsp;|&nbsp; <b>Source:</b> {e(source_label)}
        </div>
        """)

        # ---------------- triage banner ----------------
        render_html(f"""
        <div style="background:{assess['color']};color:#fff;padding:12px 20px;border-radius:8px;font-size:18px;font-weight:bold;letter-spacing:0.5px;margin-bottom:10px;">
          TRIAGE: {e(assess['triage'])}
        </div>
        """)
        for note in assess["notes"]:
            st.warning(note)

        # ---------------- headline vitals ----------------
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Average Heart Rate", f"{avg_hr} BPM")
        c2.metric("Normal Beats (N)", f"{normal_count} beats")
        c3.metric("Abnormal Beats", f"{anomaly_count} beats")
        c4.metric("Classifier Accuracy", f"{model_acc * 100:.1f}%")

        # ---------------- animated monitor ----------------
        wav_b64 = base64.b64encode(generate_ecg_audio(r_peaks, y_pred, len(cleaned_ecg), ecg_fs=fs)).decode("utf-8")
        step = max(1, len(cleaned_ecg) // 4000)
        t_v = np.round(np.arange(0, len(cleaned_ecg), step) / fs, 4).tolist()
        y_v = np.round(cleaned_ecg[::step], 4).tolist()
        dur = round(len(cleaned_ecg) / fs, 3)
        pks = [{"t": round(float(pk / fs), 4), "y": round(float(cleaned_ecg[pk]), 4), "lbl": lbl, "norm": bool(lbl == NORMAL_LABEL), "col": COLOR_MAP.get(lbl, '#ef4444')} for pk, lbl in zip(r_peaks, y_pred)]
        src_txt = html.escape(source_label)
        hr_col = "#4ade80" if 60 <= avg_hr <= 100 else "#f87171"
        components.html(f"""
        <meta charset="utf-8">
        <div style="background:#0f172a;border:1px solid #334155;border-radius:10px;padding:14px;font-family:sans-serif;color:#f8fafc;">
          <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px;">
            <div>
              <button id="pBtn" style="background:#2563eb;color:#fff;border:none;padding:8px 18px;border-radius:6px;font-weight:bold;cursor:pointer;">&#9654; Play</button>
              <button id="rBtn" style="background:#334155;color:#fff;border:none;padding:8px 12px;border-radius:6px;margin-left:6px;cursor:pointer;">&#8634; Reset</button>
              <span id="tTxt" style="margin-left:10px;font-family:monospace;color:#94a3b8;">0.00s / {dur:.2f}s</span>
            </div>
            <div style="text-align:center;"><span style="font-size:11px;color:#94a3b8;">HR</span> <span style="font-size:30px;font-weight:bold;font-family:monospace;color:{hr_col};">{avg_hr}</span> <span style="font-size:11px;color:#94a3b8;">BPM</span></div>
            <span id="badge" style="padding:5px 12px;border-radius:16px;font-size:13px;font-weight:bold;background:#1e293b;color:#94a3b8;">Click &#9654; Play to Start</span>
          </div>
          <div style="font-size:11px;color:#64748b;margin-bottom:8px;">LEAD: CH-1 &nbsp;|&nbsp; SAMPLING: {fs} Hz &nbsp;|&nbsp; GRID: 0.04 s / 0.20 s &nbsp;|&nbsp; SOURCE: {src_txt}</div>
          <canvas id="cv" style="width:100%;height:350px;display:block;background:#020617;border-radius:8px;"></canvas>
          <audio id="aud" src="data:audio/wav;base64,{wav_b64}" preload="auto"></audio>
        </div>
        <script>
          const tD={json.dumps(t_v)},yD={json.dumps(y_v)},pks={json.dumps(pks)},dur={dur};
          const cv=document.getElementById("cv"),ctx=cv.getContext("2d"),aud=document.getElementById("aud");
          const pBtn=document.getElementById("pBtn"),rBtn=document.getElementById("rBtn"),tTxt=document.getElementById("tTxt"),badge=document.getElementById("badge");
          const yMin=Math.min(...yD)-0.15,yMax=Math.max(...yD)+0.2;
          function fit(){{const r=cv.getBoundingClientRect();cv.width=r.width*devicePixelRatio;cv.height=r.height*devicePixelRatio;ctx.scale(devicePixelRatio,devicePixelRatio);}}
          fit(); window.onresize=()=>{{fit();draw(aud.currentTime);}};
          function draw(ct){{
            const w=cv.getBoundingClientRect().width,h=cv.getBoundingClientRect().height,pL=40,pR=15,pT=15,pB=25,pW=w-pL-pR,pH=h-pT-pB;
            ctx.clearRect(0,0,w,h);
            const pxs=pW/dur;
            if(pxs*0.04>=4){{ctx.strokeStyle="rgba(239,68,68,0.10)";ctx.lineWidth=0.5;for(let t=0;t<=dur+1e-9;t+=0.04){{let gx=pL+(t/dur)*pW;ctx.beginPath();ctx.moveTo(gx,pT);ctx.lineTo(gx,pT+pH);ctx.stroke();}}}}
            if(pxs*0.2>=8){{ctx.strokeStyle="rgba(239,68,68,0.25)";ctx.lineWidth=0.8;for(let t=0;t<=dur+1e-9;t+=0.2){{let gx=pL+(t/dur)*pW;ctx.beginPath();ctx.moveTo(gx,pT);ctx.lineTo(gx,pT+pH);ctx.stroke();}}}}
            ctx.fillStyle="#64748b";ctx.font="10px monospace";
            const stp=Math.max(1,Math.ceil(45/pxs));for(let s=0;s<=dur;s+=stp){{ctx.fillText(s+"s",pL+(s/dur)*pW-8,h-8);}}
            ctx.strokeStyle="#1e293b"; ctx.lineWidth=1;
            for(let i=0;i<=4;i++){{let gy=pT+(pH*i)/4;ctx.beginPath();ctx.moveTo(pL,gy);ctx.lineTo(w-pR,gy);ctx.stroke();}}
            ctx.strokeStyle=ct>0?"rgba(56,189,248,0.25)":"#38bdf8"; ctx.lineWidth=ct>0?1.3:1.8; ctx.beginPath();
            for(let i=0;i<tD.length;i++){{let x=pL+(tD[i]/dur)*pW,y=pT+pH-((yD[i]-yMin)/(yMax-yMin))*pH;i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);}} ctx.stroke();
            if(ct>0){{ctx.save();ctx.strokeStyle="#38bdf8";ctx.shadowColor="#0ea5e9";ctx.shadowBlur=10;ctx.lineWidth=4.2;ctx.beginPath();let s=false;
              for(let i=0;i<tD.length;i++){{if(tD[i]>ct)break;let x=pL+(tD[i]/dur)*pW,y=pT+pH-((yD[i]-yMin)/(yMax-yMin))*pH;if(!s){{ctx.moveTo(x,y);s=true;}}else ctx.lineTo(x,y);}} ctx.stroke();ctx.restore();}}
            let hitB=null;
            for(const p of pks){{let px=pL+(p.t/dur)*pW,py=pT+pH-((p.y-yMin)/(yMax-yMin))*pH,hit=Math.abs(ct-p.t)<0.14&&ct>0;if(hit)hitB=p;
              ctx.fillStyle=p.col;ctx.strokeStyle="#fff";ctx.lineWidth=hit?2.5:1;
              if(p.norm){{ctx.beginPath();ctx.arc(px,py,hit?7.5:4.5,0,6.28);ctx.fill();if(hit)ctx.stroke();}}
              else{{let r=hit?11:7;ctx.beginPath();ctx.moveTo(px,py-r);ctx.lineTo(px+r,py);ctx.lineTo(px,py+r);ctx.lineTo(px-r,py);ctx.closePath();ctx.fill();ctx.stroke();}}}}
            let cx=pL+(Math.min(ct,dur)/dur)*pW;ctx.strokeStyle="#facc15";ctx.lineWidth=2.5;ctx.beginPath();ctx.moveTo(cx,pT);ctx.lineTo(cx,h-pB);ctx.stroke();
            tTxt.textContent=ct.toFixed(2)+"s / "+dur.toFixed(2)+"s";
            if(hitB){{badge.style.background=hitB.norm?"#14532d":"#7f1d1d";badge.style.color=hitB.norm?"#86efac":"#fca5a5";badge.textContent=hitB.norm?"\\u25CF Normal ("+hitB.t.toFixed(2)+"s)":"\\u26A0 ALARM: "+hitB.lbl;}}
          }}
          function loop(){{draw(aud.currentTime);if(!aud.paused&&!aud.ended)requestAnimationFrame(loop);else if(aud.ended)pBtn.textContent="\\u25B6 Play";}}
          pBtn.onclick=()=>{{if(aud.paused){{if(aud.ended)aud.currentTime=0;aud.play();pBtn.textContent="\\u23F8 Pause";requestAnimationFrame(loop);}}else{{aud.pause();pBtn.textContent="\\u25B6 Play";}}}};
          rBtn.onclick=()=>{{aud.pause();aud.currentTime=0;pBtn.textContent="\\u25B6 Play";badge.style.background="#1e293b";badge.style.color="#94a3b8";badge.textContent="Click \\u25B6 Play to Start";draw(0);}};
          draw(0);
        </script>
        """, height=450)

        # ---------------- measurements + machine interpretation ----------------
        st.subheader("Measurements")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Ventricular Rate", f"{meas['mean_hr']} BPM", help="Normal 60-100 BPM")
        m2.metric("Mean R-R", f"{meas['mean_rr_ms']} ms", help="Normal 600-1000 ms")
        m3.metric("SDNN", f"{meas['sdnn_ms']} ms")
        m4.metric("RMSSD", f"{meas['rmssd_ms']} ms")
        m5.metric("Longest R-R", f"{meas['max_rr_s']} s", help="Normal < 2.0 s")
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Beats Analysed", f"{n_beats}")
        k2.metric("HR Range", f"{meas['min_hr']} - {meas['max_hr']}")
        k3.metric("Ectopic Burden", f"{assess['abn_pct']:.1f}%")
        k4.metric("PVC Burden", f"{assess['pvc_pct']:.1f}%")
        k5.metric("Avg Confidence", f"{conf_mean:.0f}%")

        st.subheader("Machine Interpretation")
        render_html(f"""
        <div style="background:#f8fafc;border:1px solid #cbd5e1;border-left:8px solid {assess['color']};padding:12px 18px;font-family:'Courier New',monospace;color:#0f172a;font-size:15px;border-radius:6px;">
          {'<br>'.join(e(s) for s in assess['statements'])}<br>
          <b>OVERALL: {e(assess['overall'])}</b><br>
          <span style="font-size:12px;color:#475569;">*** AUTOMATED INTERPRETATION - UNCONFIRMED - REQUIRES PHYSICIAN REVIEW ***</span>
        </div>
        """)

        # ---------------- findings ----------------
        st.subheader("Findings")
        find_df = pd.DataFrame([{"Severity": SEV_LABEL[f["sev"]], "Finding": f["title"], "Detail": f["detail"]} for f in assess["findings"]])
        st.dataframe(find_df, use_container_width=True, hide_index=True)

        # ---------------- automatic precautions ----------------
        st.subheader("Precautions & Assessment Based on This Recording")
        if assess["immediate"]:
            st.error("**Immediate precautions**\n\n" + "\n".join(f"- {x}" for x in assess["immediate"]))
        pc1, pc2, pc3 = st.columns(3)
        with pc1:
            st.markdown("**Follow-up & tests**")
            for x in assess["follow"]:
                st.markdown(f"- {x}")
        with pc2:
            st.markdown("**Lifestyle & self-care**")
            for x in assess["life"] or ["No specific lifestyle changes needed beyond routine healthy habits."]:
                st.markdown(f"- {x}")
        with pc3:
            st.markdown("**Seek emergency care if**")
            for x in assess["warn"] or ["Any new chest pain, fainting or severe breathlessness."]:
                st.markdown(f"- {x}")

        # ---------------- breakdown + logs ----------------
        counts_df = pd.Series(y_pred).value_counts().reset_index()
        counts_df.columns = ["Beat Classification", "Count"]
        counts_df["Percent"] = (counts_df["Count"] / n_beats * 100).round(1)

        beat_df = build_beat_table(r_peaks, y_pred, X_patient, proba, fs, y_true)
        abn_df = beat_df[beat_df["Flag"] == "ABNORMAL"]
        abn_view_cols = ["Time_s", "Predicted_Class", "Pre_RR_s", "Confidence_pct"] + (["Ground_Truth_Annotation"] if y_true is not None else [])
        abn_view = abn_df[abn_view_cols].rename(columns={"Time_s": "Time (sec)", "Predicted_Class": "Predicted", "Pre_RR_s": "Pre-RR (sec)", "Confidence_pct": "Confidence (%)", "Ground_Truth_Annotation": "Ground Truth"})

        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("Arrhythmia Breakdown")
            st.dataframe(counts_df, use_container_width=True, hide_index=True)
        with col_right:
            st.subheader("Detected Abnormal Beats Log")
            if anomaly_count > 0:
                st.dataframe(abn_view, use_container_width=True, hide_index=True)
            else:
                st.info("No arrhythmias detected.")

        with st.expander("Full beat-by-beat table"):
            st.dataframe(beat_df, use_container_width=True, hide_index=True)

        # ---------------- exports ----------------
        st.subheader("Reports & Export")
        summary_df = build_summary_df(rid, hospital_name, patient, source_label, ts, meas, assess, n_beats, anomaly_count)
        svg = build_strip_svg(cleaned_ecg, r_peaks, y_pred, fs)
        report_html = build_report_html(rid, hospital_name, patient, source_label, ts, meas, assess, counts_df, abn_view, svg, model_acc, n_beats, anomaly_count)

        d1, d2, d3 = st.columns(3)
        d1.download_button("Download Beat-by-Beat CSV", data=beat_df.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"{rid}_beats.csv", mime="text/csv")
        d2.download_button("Download Clinical Summary CSV", data=summary_df.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"{rid}_summary.csv", mime="text/csv")
        d3.download_button("Download Printable Report (HTML)", data=report_html.encode("utf-8"),
                           file_name=f"{rid}_report.html", mime="text/html")
        st.caption("Open the HTML report in a browser and use Print > Save as PDF for a hospital-style PDF copy.")

        st.subheader("Patient Copy (plain-language report)")
        st.caption("Written in simple words for the patient. Add the doctor's name and remarks in the sidebar before downloading.")
        patient_html = build_patient_report_html(rid, hospital_name, patient, ts, meas, assess, svg, reviewer, remarks)
        pcol1, pcol2 = st.columns([1, 2])
        pcol1.download_button("Download Patient Copy (HTML)", data=patient_html.encode("utf-8"),
                              file_name=f"{rid}_patient_copy.html", mime="text/html")
        if p_email.strip():
            mail_body = (f"Dear {patient['Patient name']},\n\n{PATIENT_TRIAGE[assess['sev']]}\n\n"
                         f"Your ECG report (ID {rid}) is attached. Please keep it and show it to your doctor.\n\n{hospital_name}")
            mailto = f"mailto:{quote(p_email.strip(), safe='@')}?subject={quote('Your ECG Report - ' + rid)}&body={quote(mail_body)}"
            pcol2.markdown(f'<a href="{html.escape(mailto)}">Open email draft to patient</a> (attach the downloaded patient copy)', unsafe_allow_html=True)
        else:
            pcol2.caption("Enter the patient's email in the sidebar to get a ready-to-send email draft.")
        with st.expander("Preview patient copy"):
            components.html(patient_html, height=900, scrolling=True)

        st.caption("Automated screening aid for educational use. It is not a medical diagnosis; a qualified physician must confirm all findings.")

with tab2:
    st.subheader("1. Basis of Classification: ECG Feature Importance")
    fi_df = pd.DataFrame({"ECG Feature": FEATURE_NAMES, "Importance (%)": np.round(model.feature_importances_ * 100, 2)}).sort_values("Importance (%)", ascending=True)
    fig_fi = px.bar(fi_df, x="Importance (%)", y="ECG Feature", orientation="h", text="Importance (%)", color="Importance (%)", color_continuous_scale="Teal")
    fig_fi.update_layout(height=320, showlegend=False)
    st.plotly_chart(fig_fi, use_container_width=True)

    st.subheader("2. Confusion Matrix (MIT-BIH Test Split)")
    labels_sorted = sorted(list(set(y_test)))
    cm = confusion_matrix(y_test, y_test_pred, labels=labels_sorted)
    st.plotly_chart(px.imshow(cm, text_auto=True, x=labels_sorted, y=labels_sorted, color_continuous_scale="Blues"), use_container_width=True)

    st.subheader("3. Classification Report (Precision, Recall, F1-Score)")
    st.dataframe(pd.DataFrame(classification_report(y_test, y_test_pred, output_dict=True)).transpose().round(3), use_container_width=True)