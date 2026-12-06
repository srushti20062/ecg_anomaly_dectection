import io
import os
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
import joblib
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import gcd
from scipy.signal import resample_poly, find_peaks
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
    'R': 'Right Bundle Branch Block (RBBB)',
    'P': 'Paced Beat (P)'
}
LABEL_TO_CODE = {v: k for k, v in BEAT_CLASSES.items()}
NORMAL_LABEL = BEAT_CLASSES['N']
PVC_LABEL = BEAT_CLASSES['V']
APB_LABEL = BEAT_CLASSES['A']
LBBB_LABEL = BEAT_CLASSES['L']
RBBB_LABEL = BEAT_CLASSES['R']
PACED_LABEL = BEAT_CLASSES['P']

# beat symbols used in the MIT-BIH annotation files -> the 6 classes used here
SYMBOL_MAP = {'N': 'N', 'e': 'N', 'j': 'N', 'L': 'L', 'R': 'R', 'A': 'A', 'a': 'A', 'S': 'A', 'J': 'A', 'V': 'V', 'E': 'V', '/': 'P'}
# every annotation that marks a heartbeat (keeps R-R intervals correct around unclassified beats)
ALL_BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")

COLOR_MAP = {
    'Normal Beat (N)': '#2ca02c',
    'Premature Ventricular Contraction (PVC)': '#d62728',
    'Atrial Premature Beat (APB)': '#ff7f0e',
    'Left Bundle Branch Block (LBBB)': '#9467bd',
    'Right Bundle Branch Block (RBBB)': '#8c564b',
    'Paced Beat (P)': '#14b8a6'
}

FEATURE_NAMES = [
    "Pre-RR Interval (sec)",
    "Post-RR Interval (sec)",
    "R-Peak Amplitude (relative)",
    "QRS Peak-to-Peak Height (relative)",
    "Beat Waveform Energy (relative std)",
    "Pre-RR / Post-RR Ratio",
    "Pre-RR vs Recent Average",
    "Post-RR vs Recent Average",
    "QRS Width (sec)",
    "QRS Direction (up/down)",
    "Waveform Shape (16 samples)"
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
N_FEATURES = 26


def fix_polarity(sig):
    """Flip the trace if the main QRS deflection points downward (inverted lead)."""
    sig = np.asarray(sig, dtype=float)
    med = np.median(sig)
    hi = np.percentile(sig, 99.5) - med
    lo = med - np.percentile(sig, 0.5)
    return -sig if lo > 1.3 * hi else sig


def resample_to_360(raw, fs_in):
    """Resample any sampling rate to 360 Hz so beat timing matches the training data."""
    raw = np.asarray(raw, dtype=float)
    fs_in = int(round(fs_in))
    if fs_in == 360:
        return raw
    g = gcd(360, fs_in)
    return resample_poly(raw, 360 // g, fs_in // g)


def beat_feature_matrix(sig, peaks, fs):
    """26 features per beat: 10 timing/shape numbers + 16 waveform samples.
    Amplitudes are divided by the recording's own typical beat height, so the
    result does not depend on units (mV, uV, ADC counts) or gain."""
    sig = np.asarray(sig, dtype=float)
    peaks = np.asarray(peaks, dtype=int)
    w = int(0.2 * fs)
    n = len(sig)
    idx = [i for i in range(1, len(peaks) - 1) if peaks[i] - w >= 0 and peaks[i] + w < n]
    if not idx:
        return np.zeros((0, N_FEATURES)), []
    rr = np.diff(peaks) / fs
    base = float(np.median(sig))
    segs = [sig[peaks[i] - w: peaks[i] + w + 1] for i in idx]
    scale = float(np.median([np.ptp(sg) for sg in segs]))
    if scale < 1e-9:
        scale = 1.0
    half = int(0.12 * fs)
    rows = []
    for i, seg in zip(idx, segs):
        pre, post = rr[i - 1], rr[i]
        local = float(np.mean(rr[max(0, i - 8): i]))
        sc = seg - np.median(seg)
        d = np.abs(sc)
        lo_c, hi_c = max(0, w - half), min(len(d) - 1, w + half)
        k = lo_c + int(np.argmax(d[lo_c: hi_c + 1]))
        lft = rgt = k
        if d[k] > 1e-9:
            thr = 0.5 * d[k]
            while lft > 0 and d[lft - 1] >= thr:
                lft -= 1
            while rgt < len(d) - 1 and d[rgt + 1] >= thr:
                rgt += 1
        shape = sc[np.linspace(0, len(sc) - 1, 16).astype(int)] / (d[k] + 1e-9)
        rows.append([pre, post, (sig[peaks[i]] - base) / scale, np.ptp(seg) / scale, np.std(seg) / scale,
                     pre / (post + 1e-6), pre / (local + 1e-6), post / (local + 1e-6),
                     (rgt - lft) / fs, 1.0 if sc[k] >= 0 else -1.0] + list(shape))
    return np.array(rows, dtype=float), idx


def signal_quality(r_peaks, fs, X):
    """Simple quality check: are the detected beats spaced like real heartbeats?"""
    if len(r_peaks) < 3:
        return "Poor", "Too few beats were detected to judge signal quality."
    rr = np.diff(np.asarray(r_peaks)) / fs
    ok = float(np.mean((rr > 0.3) & (rr < 2.0)))
    if ok >= 0.95:
        return "Good", None
    if ok >= 0.85:
        return "Fair", f"Signal quality is fair: {100 * (1 - ok):.0f}% of R-R intervals look implausible (possible noise or missed beats)."
    return "Poor", f"Signal quality is poor: {100 * (1 - ok):.0f}% of R-R intervals look implausible. Noise or wrong sampling rate is likely - results are unreliable."


def _extract_mitbih(record_id, max_samples=None):
    fs = 360
    rec = wfdb.rdrecord(record_id, pn_dir='mitdb', sampto=max_samples)
    ann = wfdb.rdann(record_id, 'atr', pn_dir='mitdb', sampto=max_samples)
    lead = rec.sig_name.index('MLII') if 'MLII' in rec.sig_name else 0
    cleaned_ecg = fix_polarity(nk.ecg_clean(rec.p_signal[:, lead], sampling_rate=fs))
    all_idx = [i for i, sym in enumerate(ann.symbol) if sym in ALL_BEAT_SYMBOLS]
    peaks = np.asarray(ann.sample)[all_idx]
    syms = [ann.symbol[i] for i in all_idx]
    if sum(1 for sy in syms if sy in SYMBOL_MAP) >= 4:
        X, idx = beat_feature_matrix(cleaned_ecg, peaks, fs)
        keep = [j for j, i in enumerate(idx) if syms[i] in SYMBOL_MAP]
        X = X[keep]
        valid_peaks = peaks[np.array(idx, dtype=int)[keep]]
        labels = np.array([BEAT_CLASSES[SYMBOL_MAP[syms[idx[j]]]] for j in keep])
        return cleaned_ecg, fs, valid_peaks, X, labels
    _, valid_peaks, X = analyze_custom_signal(rec.p_signal[:, lead], fs=fs)
    return cleaned_ecg, fs, valid_peaks, X, None


@st.cache_data(show_spinner="Loading record from PhysioNet...")
def extract_mitbih_features(record_id, max_samples=None):
    return _extract_mitbih(record_id, max_samples)


def analyze_custom_signal(raw_signal, fs=360):
    cleaned_ecg = fix_polarity(nk.ecg_clean(np.asarray(raw_signal, dtype=float), sampling_rate=fs))
    _, info = nk.ecg_peaks(cleaned_ecg, sampling_rate=fs)
    r_peaks = np.asarray(info["ECG_R_Peaks"], dtype=int)
    X, idx = beat_feature_matrix(cleaned_ecg, r_peaks, fs)
    valid_peaks = r_peaks[np.array(idx, dtype=int)] if len(idx) else np.array([], dtype=int)
    return cleaned_ecg, valid_peaks, X


def _grid_px_per_mm(rgb):
    """Reads the pink/red ECG paper grid (1 mm small boxes) and returns pixels per mm, or None."""
    pink = (rgb[:, :, 0] - rgb[:, :, 1]) > 18
    if pink.mean() < 0.02:
        return None
    ests = []
    for prof in (pink.mean(axis=0), pink.mean(axis=1)):
        x = prof - prof.mean()
        if np.allclose(x, 0):
            continue
        ac = np.correlate(x, x, "full")[len(x) - 1:]
        ac = ac / ac[0]
        pk, _ = find_peaks(ac[:min(len(ac) - 1, 150)], height=0.05)
        pk = [q for q in pk if q >= 2]
        if not pk:
            continue
        p = float(pk[0])
        for k in range(2, 40):          # refine over many boxes for sub-pixel accuracy
            c = k * p
            lo, hi = int(round(c - 0.4 * p)), int(round(c + 0.4 * p)) + 1
            if hi >= len(ac):
                break
            p = (lo + int(np.argmax(ac[lo:hi]))) / k
        ests.append(p)
    if not ests:
        return None
    p = float(np.median(ests))
    return p if 2.0 <= p <= 100.0 else None


def _ink_bands(ink, gap=3):
    rows = ink.sum(axis=1) > 0
    bands, start, last = [], None, None
    for y, v in enumerate(rows):
        if v:
            if start is None:
                start = y
            last = y
        elif start is not None and y - last > gap:
            bands.append((start, last))
            start = None
    if start is not None:
        bands.append((start, last))
    return bands


def _measure_twelve_lead(ink_full, pxmm, paper_speed, gain, rhythm_top, h, w):
    """Reads the standard 12-lead layout (I aVR V1 V4 / II aVL V2 V5 / III aVF V3 V6 + rhythm strip):
    QRS/P/T axis from leads I and aVF, and RV5 / SV1 amplitudes. Returns None if the layout is not found."""
    px_s, px_mV = pxmm * paper_speed, pxmm * gain
    ink = ink_full.copy()
    ink[:int(0.04 * h)] = False                       # frame line / header text at the very top
    bottom = rhythm_top - 4
    if bottom < 12 * pxmm * 3:
        return None
    prof = np.convolve(ink[:bottom].sum(axis=1).astype(float), np.ones(5) / 5, mode="same")
    pk, _ = find_peaks(prof, height=0.35 * prof.max(), distance=int(25 * pxmm))
    if len(pk) != 3:
        return None
    base_y = [int(v) for v in pk]
    sp = int(np.median(np.diff(base_y)))

    # lead-column starts from the calibration pulses (short flat tops about `gain` mm above each baseline)
    cands = []
    for b in base_y:
        for dy in range(int(-(gain + 2.5) * pxmm), int(-(gain - 2.5) * pxmm) + 1):
            yy = b + dy
            if yy < 1 or yy + 2 > h:
                continue
            m = ink_full[yy - 1:yy + 2].any(axis=0)
            st0 = None
            for x, v in enumerate(np.append(m, False)):
                if v and st0 is None:
                    st0 = x
                if (not v) and st0 is not None:
                    if 1.2 * pxmm <= x - st0 <= 4.5 * pxmm:
                        cands.append(st0)
                    st0 = None
    cands = np.array(sorted(set(cands)))
    starts, exact = None, False
    if len(cands):
        x0, best = int(cands.min()), None
        for pitch in range(int(55 * pxmm), int(80 * pxmm)):
            sc = sum(1 for k in (1, 2, 3) if np.any(np.abs(cands - (x0 + k * pitch)) <= 6))
            if best is None or sc > best[0]:
                best = (sc, pitch)
        if best and best[0] >= 2:
            starts, exact = [x0 + k * best[1] for k in range(4)] + [w], True
    if starts is None:
        cols = np.where(ink[:bottom].any(axis=0))[0]
        x0 = int(cols.min())
        starts = [int(x0 + k * (w - x0) / 4.0) for k in range(5)]

    def trace_arrays(y0, y1):
        y0, y1 = max(0, y0), min(h - 1, y1)
        sub = ink[y0:y1 + 1]
        n = sub.shape[1]
        top, bot, mid = (np.full(n, np.nan) for _ in range(3))
        for c in range(n):
            ys = np.where(sub[:, c])[0]
            if len(ys) == 0 or len(ys) > 0.9 * sub.shape[0]:
                continue
            top[c], bot[c], mid[c] = ys.min() + y0, ys.max() + y0, ys.mean() + y0
        return top, bot, mid

    arr = [trace_arrays(b - sp // 2, min(b + sp // 2, bottom)) for b in base_y]

    def lead(r, c):
        top, bot, mid = arr[r]
        xa, xb = int(starts[c] + 14 * pxmm), int(starts[c + 1] - 1.5 * pxmm)
        if xb - xa < 30:
            return None
        ext = np.nan_to_num(bot - top)[xa:xb]
        if ext.size == 0 or ext.max() < 1.0 * pxmm:
            return None
        base = np.nanmedian(mid[xa:xb])
        pks, _ = find_peaks(ext, height=0.45 * ext.max(), distance=int(0.35 * px_s))
        R, S, P_, T_ = [], [], [], []
        for p in pks:
            xr = xa + int(p)
            if xr - 0.30 * px_s < xa or xr + 0.15 * px_s > xb:
                continue
            wq = slice(int(xr - 0.07 * px_s), int(xr + 0.07 * px_s) + 1)
            R.append(max(np.nanmax(base - top[wq]), 0.0))
            S.append(max(np.nanmax(bot[wq] - base), 0.0))
            for lst, sl in ((P_, slice(int(xr - 0.24 * px_s), int(xr - 0.09 * px_s))),
                            (T_, slice(int(xr + 0.11 * px_s), min(int(xr + 0.42 * px_s), xb)))):
                d = base - mid[sl]
                d = d[np.isfinite(d)]
                if len(d):
                    lst.append(d[np.argmax(np.abs(d))])
        if not R:
            return None
        med = lambda v: float(np.median(v)) if len(v) else None
        return {"R": med(R), "S": med(S), "net": med(R) - med(S), "P": med(P_), "T": med(T_)}

    I, aVF, V1, V5 = lead(0, 0), lead(2, 1), lead(0, 2), lead(1, 3)

    def axis(key, min_mV):
        if I is None or aVF is None or I[key] is None or aVF[key] is None:
            return None
        x, y = I[key] / px_mV, aVF[key] / px_mV
        if np.hypot(x, y) < min_mV:
            return None
        return float(np.degrees(np.arctan2(2.0 / np.sqrt(3.0) * y, x)))

    return {"qrs_axis": axis("net", 0.10), "p_axis": axis("P", 0.06), "t_axis": axis("T", 0.10),
            "rv5": None if V5 is None else V5["R"] / px_mV, "sv1": None if V1 is None else V1["S"] / px_mV,
            "column_starts_from_pulses": exact}


def digitize_ecg_image(img_file, paper_speed=25, row_mode="Auto (bottom rhythm strip)", manual_rows=(60, 80),
                       fallback_duration=10, target_fs=360, gain=10):
    """Turns an ECG picture into a signal. If the paper grid is visible, time is measured from the grid
    (paper speed), so the heart rate no longer depends on a guessed duration."""
    img = Image.open(img_file).convert("RGB")
    rgb = np.array(img, dtype=float)
    h, w, _ = rgb.shape
    gray = rgb.mean(axis=2)
    lo, med = float(np.percentile(gray, 1)), float(np.median(gray))
    ink = gray < min(160.0, lo + 0.4 * (med - lo))
    pxmm = _grid_px_per_mm(rgb)

    # ---- choose the rows (the strip) to read
    note_rows = "whole image"
    twelve = None
    y0, y1 = int(h * 0.02), int(h * 0.98)
    if row_mode.startswith("Manual"):
        y0, y1 = int(h * manual_rows[0] / 100.0), max(int(h * manual_rows[1] / 100.0), int(h * manual_rows[0] / 100.0) + 5)
        note_rows = f"manual rows {manual_rows[0]}-{manual_rows[1]}%"
    elif row_mode.startswith("Auto") and (h / float(w)) > 0.35:
        cands = [(a0, a1) for (a0, a1) in _ink_bands(ink)
                 if a1 - a0 >= max(15, int(0.02 * h)) and ink[a0:a1 + 1].any(axis=0).mean() >= 0.75]
        if cands:
            y0, y1 = cands[-1]
            note_rows = "bottom rhythm strip (auto-detected)"
            if pxmm and len(cands) >= 2:
                try:
                    twelve = _measure_twelve_lead(ink, pxmm, float(paper_speed), float(gain), y0, h, w)
                except Exception:
                    twelve = None
    y1 = min(y1, h - 1)
    sub_ink = ink[y0:y1 + 1]
    cols = np.where(sub_ink.any(axis=0))[0]
    if len(cols) < 20:
        sub_ink = ink
        y0, y1 = 0, h - 1
        cols = np.where(sub_ink.any(axis=0))[0]
    # skip the calibration pulse / lead label at the left (about 10 mm) and a thin margin at the right
    x_trim = int(10 * pxmm) if pxmm else int(0.04 * w)
    x0 = min(max(x_trim, int(cols.min())), int(cols.max()) - 10)
    x1 = int(cols.max()) + 1
    block = sub_ink[:, x0:x1]
    band_h = block.shape[0]

    ymid = np.full(block.shape[1], np.nan)
    top = np.full(block.shape[1], np.nan)
    bot = np.full(block.shape[1], np.nan)
    for c in range(block.shape[1]):
        ys = np.where(block[:, c])[0]
        if len(ys) == 0 or len(ys) > 0.85 * band_h:     # empty column or a vertical frame line
            continue
        ymid[c], top[c], bot[c] = ys.mean(), ys.min(), ys.max()
    if np.all(np.isnan(ymid)):
        raise ValueError("No ECG trace could be found in the image.")
    base = np.nanmedian(ymid)
    val = np.where((base - top) >= (bot - base), base - top, -(bot - base))   # keep the tallest swing (R peaks)
    for i in range(len(val)):
        if np.isnan(val[i]):
            val[i] = val[i - 1] if i > 0 else 0.0

    width_px = x1 - x0
    calibrated = False
    duration = float(fallback_duration)
    if pxmm:
        d = width_px / (pxmm * float(paper_speed))
        if 2.0 <= d <= 60.0:
            duration, calibrated = d, True
    if calibrated:
        note = (f"Grid detected ({pxmm:.2f} px per mm) at {paper_speed} mm/s: the strip is {duration:.2f} s long "
                f"({note_rows}). Heart rate is measured from the paper grid.")
        label = f"grid-calibrated, {duration:.1f} s"
    else:
        note = (f"No usable ECG grid was found, so the strip length was assumed to be {duration:.0f} s ({note_rows}). "
                "Heart rate is only as accurate as this guess.")
        label = f"duration assumed {duration:.0f} s"

    wave = val - np.median(val)
    wave = (wave / (np.percentile(np.abs(wave), 98) + 1e-6)) * 1.05
    signal = np.interp(np.linspace(0, 1, int(duration * target_fs)), np.linspace(0, 1, len(wave)), wave)
    crop = Image.fromarray(rgb[y0:y1 + 1, x0:x1].astype(np.uint8))
    return dict(signal=signal, duration=duration, calibrated=calibrated, px_per_mm=pxmm, crop=crop, note=note, label=label, twelve=twelve)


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
    paced = counts[PACED_LABEL]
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

    # ---- paced beats -----------------------------------------------------
    if paced > 0:
        dp = pct(paced)
        if dp >= 50:
            add(1, "Paced rhythm", f"{paced} of {n} beats ({dp:.0f}%) are triggered by a pacemaker.",
                follow=["Keep your scheduled pacemaker (device) check-ups and carry your pacemaker ID card.",
                        "Paced beats look wide and different on the ECG by design - this is expected with a pacemaker."],
                life=["Tell every doctor and dentist that you have a pacemaker."],
                warn=["Dizziness, fainting, a very slow pulse or hiccups that will not stop (possible pacemaker lead problem)."])
        else:
            add(1, "Intermittent paced beats", f"{paced} of {n} beats ({dp:.0f}%) appear to be pacemaker-triggered.",
                follow=["Confirm the pacing pattern with your cardiology or device clinic."])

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
        notes.append("Waveform was digitized from an image, so fine details can be lost and reliability is lower than with a digital recording.")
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
    if paced and pct(paced) >= 50:
        statements.append("PACED RHYTHM")
    elif irregular:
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


def compute_intervals(cleaned_ecg, r_peaks, fs, normal_mask, mean_rr_s):
    """P, PR, QRS, QT, QTc and T durations (ms) from the wave boundaries found by neurokit2.
    Median over normal beats (all beats if there are too few). Returns None for anything it cannot measure."""
    out = {"p_dur": None, "pr": None, "qrs": None, "qt": None, "qtc": None, "t_dur": None}
    peaks = np.asarray(r_peaks, dtype=int)
    idx = np.where(np.asarray(normal_mask))[0]
    if len(idx) < 3:
        idx = np.arange(len(peaks))
    if len(idx) < 3:
        return out
    waves = None
    for method in ("dwt", "cwt"):
        try:
            _, w = nk.ecg_delineate(cleaned_ecg, peaks, sampling_rate=fs, method=method)
            if w:
                waves = w
                break
        except Exception:
            continue
    if waves is None:
        return out

    def arr(key):
        v = waves.get(key)
        if v is None or len(v) != len(peaks):
            return None
        return np.array(v, dtype=float)

    def med(a, b, lo, hi):
        if a is None or b is None:
            return None
        d = (b[idx] - a[idx]) / fs * 1000.0
        d = d[np.isfinite(d) & (d >= lo) & (d <= hi)]
        return float(np.median(d)) if len(d) >= 3 else None

    p_on, p_off = arr("ECG_P_Onsets"), arr("ECG_P_Offsets")
    q_on, q_off = arr("ECG_R_Onsets"), arr("ECG_R_Offsets")
    t_on, t_off = arr("ECG_T_Onsets"), arr("ECG_T_Offsets")
    out["p_dur"] = med(p_on, p_off, 40, 200)
    out["pr"] = med(p_on, q_on, 80, 350)
    out["qrs"] = med(q_on, q_off, 50, 200)
    out["qt"] = med(q_on, t_off, 250, 650)
    out["t_dur"] = med(t_on, t_off, 80, 400)
    if out["qt"] is not None and mean_rr_s and mean_rr_s > 0:
        out["qtc"] = out["qt"] / float(np.sqrt(mean_rr_s))      # Bazett
    return out


def interval_lines(meas, iv):
    f = lambda v: "n/a" if v is None else f"{v:.0f} ms"

    def ax(key):
        if key not in iv:
            return "needs 12 leads"
        return "n/a (wave too small)" if iv[key] is None else f"{iv[key]:.0f} deg"

    if "rv5" in iv:
        if iv["rv5"] is not None and iv.get("sv1") is not None:
            rv, rs = f"{iv['rv5']:.2f}/{iv['sv1']:.2f} mV", f"{iv['rv5'] + iv['sv1']:.2f} mV"
        else:
            rv = rs = "n/a"
    else:
        rv = rs = "needs 12 leads"
    return [("Heart Rate", f"{meas['mean_hr']} bpm"), ("P Duration", f(iv["p_dur"])), ("QRS Duration", f(iv["qrs"])),
            ("T Duration", f(iv["t_dur"])), ("PR Interval", f(iv["pr"])), ("QT Interval", f(iv["qt"])),
            ("QTc Interval", f(iv["qtc"])), ("P Axis", ax("p_axis")), ("QRS Axis", ax("qrs_axis")), ("T Axis", ax("t_axis")),
            ("RV5/SV1", rv), ("RV5+SV1", rs)]


def conclusion_lines(assess):
    fix = lambda t: t.capitalize().replace(" ecg", " ECG").replace("pvc", "PVC").replace("bbb", "BBB")
    lines = [fix(x) for x in assess["statements"]]
    lines.append({"NORMAL ECG": "Normal ECG", "BORDERLINE ECG": "Borderline ECG", "ABNORMAL ECG": "Abnormal ECG"}[assess["overall"]])
    return lines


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
        "R_Amplitude_rel": np.round(X_patient[:, 2], 3),
        "QRS_PeakToPeak_rel": np.round(X_patient[:, 3], 3),
        "Waveform_StdDev_rel": np.round(X_patient[:, 4], 4),
        "QRS_Width_s": np.round(X_patient[:, 8], 3),
        "Beat_Code": [LABEL_TO_CODE.get(l, "?") for l in y_pred],
        "Predicted_Class": y_pred,
        "Confidence_pct": np.round(proba.max(axis=1) * 100, 1),
        "Flag": np.where(y_pred == NORMAL_LABEL, "NORMAL", "ABNORMAL"),
    })
    if y_true is not None:
        df["Ground_Truth_Annotation"] = y_true
        df["Match"] = np.where(np.asarray(y_true) == y_pred, "YES", "NO")
    return df


def build_summary_df(rid, hospital, patient, source_label, ts, meas, assess, n, abn, intervals=None):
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
    if intervals is not None:
        for name, val in interval_lines(meas, intervals):
            row("Machine-style report", name, val)
        for i, c in enumerate(conclusion_lines(assess), 1):
            row("Machine-style report", f"Conclusion {i}", c)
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


def build_report_html(rid, hospital, patient, source_label, ts, meas, assess, counts_df, abn_df, svg, model_acc, n, abn, intervals=None):
    e = html.escape
    li = lambda items: "".join(f"<li>{e(i)}</li>" for i in items) or "<li>None</li>"
    pt = "".join(f"<tr><th>{e(k)}</th><td>{e(str(v))}</td></tr>" for k, v in patient.items())
    ms = "".join(f"<tr><td>{e(a)}</td><td><b>{e(b)}</b></td><td>{e(c)}</td></tr>" for a, b, c in measurement_rows(meas, n, abn))
    fd = "".join(f"<tr><td style='color:{SEV_COLOR[f['sev']]};font-weight:bold'>{SEV_LABEL[f['sev']]}</td><td>{e(f['title'])}</td><td>{e(f['detail'])}</td></tr>" for f in assess["findings"])
    imm = f"<h3>Immediate Precautions</h3><div class='warn'><ul>{li(assess['immediate'])}</ul></div>" if assess["immediate"] else ""
    notes = f"<h3>Data-Quality Notes</h3><ul>{li(assess['notes'])}</ul>" if assess["notes"] else ""
    abn_html = abn_df.head(60).to_html(index=False, border=0, classes="t") if len(abn_df) else "<p>No abnormal beats detected.</p>"
    iv_html = ""
    if intervals is not None:
        cells = "".join(f"<tr><th>{e(a)}</th><td>{e(b)}</td></tr>" for a, b in interval_lines(meas, intervals))
        concl = "".join(f"<li>{e(c)}</li>" for c in conclusion_lines(assess))
        iv_html = (f"<h3>Machine-Style Interval Report</h3><table>{cells}</table><p><b>Conclusion</b></p><ol>{concl}</ol>"
                   "<p class='sm'>Intervals are estimated from a single lead (median of normal beats; QTc by Bazett). "
                   "Axes and RV5/SV1 appear only for a 12-lead picture.</p>")
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>ECG Report {e(rid)}</title><style>{REPORT_CSS}</style></head><body>
<div class="hdr"><h1>{e(hospital.upper())}</h1><h2>Department of Cardiac Diagnostics - Automated ECG Analysis Report</h2></div>
<h3>Patient &amp; Study Details</h3>
<table><tr><th>Report ID</th><td>{e(rid)}</td><th>Generated</th><td>{e(ts)}</td></tr><tr><th>Signal source</th><td colspan="3">{e(source_label)}</td></tr></table>
<table style="margin-top:6px">{pt}</table>
<div class="tri" style="background:{assess['color']}">{e(assess['triage'])}</div>
<h3>Rhythm Strip</h3>{svg}
<h3>Measurements</h3><table><tr><th>Parameter</th><th>Value</th><th>Reference</th></tr>{ms}</table>
{iv_html}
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
<div class="foot">Classifier: Random Forest trained on MIT-BIH Arrhythmia Database records; accuracy on unseen patients {model_acc * 100:.1f}%. This report is generated by an automated screening tool for educational and decision-support use. It is not a medical diagnosis and does not replace a 12-lead ECG or evaluation by a qualified doctor.</div>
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
        ("paced rhythm", "Your heartbeat is being set by a pacemaker. This is expected."),
        ("paced beats", "Some of your heartbeats are triggered by a pacemaker."),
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
<p class="sm">Green letter N = normal beat. Red letters mark beats the computer flagged (V = early beat from lower chambers, A = early beat from upper chambers, L / R = bundle branch pattern, P = pacemaker beat).</p>
<h3>What We Found</h3><ul>{found}</ul>
<h3>What You Should Do</h3><ul>{li(do_list)}</ul>
<h3>Get Emergency Help Right Away If</h3><div class="red"><ul>{li(assess['warn'] or ['You have new chest pain, fainting or severe breathlessness.'])}</ul></div>
<h3>Doctor's Remarks</h3><div class="remarks">{rem}</div>
<div class="sig"><div>{reviewed}</div><div>Signature: ______________________</div></div>
<div class="foot">This report was prepared with an automated ECG screening tool. It is not a final diagnosis and does not replace a 12-lead ECG or a check-up by a qualified doctor. Please keep this report and show it at your next medical visit.</div>
</body></html>"""


MODEL_FILE = "ecg_model_v2.joblib"
MODEL_VERSION = "v2-26feat-48rec-360s"
TRAIN_SECONDS = 360          # seconds of every record used for learning (lower = faster first start)
NORMAL_CAP = 700             # max normal beats per record (stops "normal" dominating)

# Patient-wise split (de Chazal DS1 / DS2 idea): the test patients are never used for the test model's learning.
DS_TRAIN = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122", "124",
            "201", "203", "205", "207", "208", "209", "215", "220", "223", "230", "102", "107"]
DS_TEST = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210", "212",
           "213", "214", "219", "221", "222", "228", "231", "232", "233", "234", "104", "217"]
ALL_RECORDS = DS_TRAIN + DS_TEST


def _cap_normals(X, y, cap, rng):
    is_n = (y == NORMAL_LABEL)
    n_idx = np.where(is_n)[0]
    if len(n_idx) > cap:
        keep = np.sort(np.concatenate([rng.choice(n_idx, size=cap, replace=False), np.where(~is_n)[0]]))
        return X[keep], y[keep]
    return X, y


def _new_forest():
    return RandomForestClassifier(n_estimators=100, min_samples_leaf=3, max_depth=20, max_samples=0.5,
                                  class_weight="balanced_subsample", n_jobs=-1, random_state=42)


def train_bundle():
    """Trains two forests: (1) on DS_TRAIN patients only, tested on different patients -> honest accuracy;
    (2) on all 48 records -> the model that is actually used for predictions."""
    rng = np.random.default_rng(42)
    data, failed = {}, []

    def load_one(rid):
        try:
            _, _, _, X, y = _extract_mitbih(rid, max_samples=360 * TRAIN_SECONDS)
            return rid, ((X, y) if (y is not None and len(X) > 0) else None), False
        except Exception:
            return rid, None, True

    try:
        bar = st.progress(0.0, text="Downloading MIT-BIH records...")
    except Exception:
        bar = None
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(load_one, r) for r in ALL_RECORDS]
        for done, fut in enumerate(as_completed(futures), start=1):
            rid, res, err = fut.result()
            if err:
                failed.append(rid)
            elif res is not None:
                data[rid] = res
            if bar is not None:
                bar.progress(done / len(ALL_RECORDS), text=f"Loaded {done} of {len(ALL_RECORDS)} records")
    if bar is not None:
        bar.progress(1.0, text="Training the classifier...")
    if len(data) < 20:
        raise RuntimeError(f"Only {len(data)} of 48 MIT-BIH records could be downloaded. Check the internet connection and run again.")

    def stack(recs, cap=None):
        Xs, ys = [], []
        for r in recs:
            if r in data:
                X, y = data[r]
                if cap:
                    X, y = _cap_normals(X, y, cap, rng)
                Xs.append(X)
                ys.append(y)
        return np.vstack(Xs), np.concatenate(ys)

    X_tr, y_tr = stack(DS_TRAIN, NORMAL_CAP)
    eval_clf = _new_forest().fit(X_tr, y_tr)
    X_te, y_te = stack(DS_TEST)
    y_pr = eval_clf.predict(X_te)

    rows = []
    for r in DS_TEST:
        if r in data:
            X, y = data[r]
            p = eval_clf.predict(X)
            ab = (y != NORMAL_LABEL)
            rows.append({"Record": r, "Beats": int(len(y)), "Accuracy (%)": round(100.0 * float(np.mean(p == y)), 2),
                         "Abnormal beats": int(ab.sum()),
                         "Abnormal found (%)": round(100.0 * float(np.mean(p[ab] != NORMAL_LABEL)), 1) if ab.any() else np.nan})

    X_all, y_all = stack(ALL_RECORDS, NORMAL_CAP)
    final = _new_forest().fit(X_all, y_all)
    if bar is not None:
        bar.empty()
    return dict(version=MODEL_VERSION, model=final, acc=float(accuracy_score(y_te, y_pr)), y_test=y_te, y_pred=y_pr,
                per_record=pd.DataFrame(rows), n_loaded=len(data), failed=failed, train_seconds=TRAIN_SECONDS)


@st.cache_resource(show_spinner="Preparing the classifier. First run trains on 48 MIT-BIH records and can take several minutes...")
def get_model_bundle():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL_FILE)
    if os.path.exists(path):
        try:
            bundle = joblib.load(path)
            if bundle.get("version") == MODEL_VERSION:
                return bundle
        except Exception:
            pass
    bundle = train_bundle()
    try:
        joblib.dump(bundle, path, compress=3)
    except Exception:
        pass
    return bundle


# ----------------------------------------------------------------------------
# VALIDATION AGAINST AN ORIGINAL READING
# ----------------------------------------------------------------------------
def label_to_class(x):
    x0 = str(x).strip()
    if x0 in SYMBOL_MAP:
        return BEAT_CLASSES[SYMBOL_MAP[x0]]
    if x0 in BEAT_CLASSES.values():
        return x0
    low = x0.lower()
    for key, code in [("normal", "N"), ("pvc", "V"), ("ventric", "V"), ("apb", "A"), ("apc", "A"), ("atrial", "A"),
                      ("lbbb", "L"), ("left", "L"), ("rbbb", "R"), ("right", "R"), ("pace", "P")]:
        if key in low:
            return BEAT_CLASSES[code]
    return None


def load_reference_annotations(df, fs_in):
    cols = {str(c).lower().strip(): c for c in df.columns}
    tcol = next((cols[k] for k in ("time_s", "time (sec)", "time (s)", "time", "seconds", "sec", "t") if k in cols), None)
    scol = next((cols[k] for k in ("sample", "samples", "sample_no", "index") if k in cols), None)
    lcol = next((cols[k] for k in ("label", "symbol", "class", "annotation", "type", "beat", "beat_code", "ground_truth_annotation") if k in cols), None)
    if lcol is None and len(df.columns) == 2:
        tcol, lcol = df.columns[0], df.columns[1]
    if lcol is None or (tcol is None and scol is None):
        return None, None, 0, "Could not find the columns. The file needs a time column (Time_s) or a Sample column, and a Label column (N, V, A, L, R or /)."
    raw_t = pd.to_numeric(df[tcol if tcol is not None else scol], errors="coerce")
    times = (raw_t / (1.0 if tcol is not None else float(fs_in))).values
    labels = df[lcol].map(label_to_class)
    ok = (raw_t.notna() & labels.notna()).values
    order = np.argsort(times[ok])
    return times[ok][order], labels.values[ok][order], int((~ok).sum()), None


def match_to_reference(pred_t, ref_t, tol=0.15):
    pred_t = np.asarray(pred_t, dtype=float)
    pairs, used = [], set()
    for ri, t in enumerate(ref_t):
        j = int(np.searchsorted(pred_t, t))
        cands = [k for k in (j - 1, j) if 0 <= k < len(pred_t)]
        if not cands:
            continue
        k = min(cands, key=lambda q: abs(pred_t[q] - t))
        if abs(pred_t[k] - t) <= tol and k not in used:
            used.add(k)
            pairs.append((ri, k))
    return pairs


def _show_agreement(ref_labels, pred_labels):
    ref_labels, pred_labels = np.asarray(ref_labels), np.asarray(pred_labels)
    agree = 100.0 * float(np.mean(ref_labels == pred_labels))
    ref_ab, pred_ab = ref_labels != NORMAL_LABEL, pred_labels != NORMAL_LABEL
    sens = 100.0 * float(np.mean(pred_ab[ref_ab])) if ref_ab.any() else None
    prec = 100.0 * float(np.mean(ref_ab[pred_ab])) if pred_ab.any() else None
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Agreement with original", f"{agree:.1f}%")
    a2.metric("Beats compared", f"{len(ref_labels)}")
    a3.metric("Abnormal beats caught", "n/a" if sens is None else f"{sens:.1f}%", help="Of the beats the original reading marks abnormal, the share the system also marked abnormal.")
    a4.metric("Abnormal calls correct", "n/a" if prec is None else f"{prec:.1f}%", help="Of the beats the system marked abnormal, the share the original reading also marks abnormal.")
    cm = pd.crosstab(pd.Series(ref_labels, name="Original reading"), pd.Series(pred_labels, name="System result"))
    st.markdown("**Confusion table** (rows = original reading, columns = system result)")
    st.dataframe(cm, use_container_width=True)
    labs = sorted(set(ref_labels) | set(pred_labels))
    with st.expander("Per-class precision / recall"):
        st.dataframe(pd.DataFrame(classification_report(ref_labels, pred_labels, labels=labs, output_dict=True, zero_division=0)).transpose().round(3), use_container_width=True)
    return np.where(ref_labels != pred_labels)[0]


def render_validation(y_pred, r_peaks, fs, y_true, meas, intervals=None):
    st.subheader("Validation Against Original Reading")
    times = np.asarray(r_peaks) / fs
    if y_true is not None:
        st.caption("This record comes with cardiologist annotations, so every beat is compared with them automatically. "
                   "Note: the live model also learned from the first 15 minutes of every MIT-BIH record, so this number is optimistic. "
                   "The honest figure is in the Model Evaluation tab, or upload a recording the model has never seen.")
        mism = _show_agreement(y_true, y_pred)
        if len(mism):
            with st.expander(f"Beats where the system disagrees ({len(mism)})"):
                st.dataframe(pd.DataFrame({"Time (sec)": np.round(times[mism], 2), "Original reading": np.asarray(y_true)[mism],
                                           "System result": np.asarray(y_pred)[mism]}).head(200), use_container_width=True, hide_index=True)
    with st.expander("Compare with your own original reading (beat labels file / heart rate)", expanded=(y_true is None)):
        st.caption("Upload the original beat labels as CSV with a Time_s (or Sample) column and a Label column (N, V, A, L, R or / for paced). "
                   "Time must be measured from the start of the signal you analysed.")
        ref_file = st.file_uploader("Original beat labels (CSV)", type=["csv"], key="ref_labels_csv")
        c1, c2, c3 = st.columns(3)
        ref_fs = c1.number_input("Reference sampling rate (Hz, if it has a Sample column)", min_value=1, max_value=5000, value=360)
        offset = c2.number_input("Time offset (s) between reference and signal", value=0.0, step=0.1)
        tol = c3.number_input("Matching tolerance (s)", min_value=0.05, max_value=0.5, value=0.15, step=0.05)
        ref_hr = st.number_input("Original reading: heart rate in BPM (0 = not available)", min_value=0, max_value=300, value=0)
        if ref_hr > 0:
            diff = meas["mean_hr"] - int(ref_hr)
            h1, h2 = st.columns(2)
            h1.metric("System heart rate vs original", f"{meas['mean_hr']} vs {int(ref_hr)} BPM", f"{diff:+d} BPM", delta_color="off")
            if abs(diff) <= 5:
                h2.success("Heart rate matches the original reading (within 5 BPM).")
            else:
                h2.warning("Heart rate differs by more than 5 BPM. Check the sampling rate and the strip duration.")
        st.markdown("**Original machine printout** (type the values printed on the report; leave 0 if not printed)")
        oc = st.columns(6)
        o_vals = {
            "P duration": oc[0].number_input("P duration (ms)", min_value=0, max_value=500, value=0),
            "PR interval": oc[1].number_input("PR interval (ms)", min_value=0, max_value=600, value=0),
            "QRS duration": oc[2].number_input("QRS duration (ms)", min_value=0, max_value=400, value=0),
            "T duration": oc[3].number_input("T duration (ms)", min_value=0, max_value=600, value=0),
            "QT interval": oc[4].number_input("QT interval (ms)", min_value=0, max_value=900, value=0),
            "QTc interval": oc[5].number_input("QTc interval (ms)", min_value=0, max_value=900, value=0),
        }
        ac = st.columns(5)
        o_ax = {
            "P axis": ac[0].number_input("P axis (deg, 0 = not printed)", min_value=-180.0, max_value=180.0, value=0.0, step=0.1),
            "QRS axis": ac[1].number_input("QRS axis (deg, 0 = not printed)", min_value=-180.0, max_value=180.0, value=0.0, step=0.1),
            "T axis": ac[2].number_input("T axis (deg, 0 = not printed)", min_value=-180.0, max_value=180.0, value=0.0, step=0.1),
        }
        o_rv5 = ac[3].number_input("RV5 (mV, 0 = not printed)", min_value=0.0, max_value=10.0, value=0.0, step=0.01)
        o_sv1 = ac[4].number_input("SV1 (mV, 0 = not printed)", min_value=0.0, max_value=10.0, value=0.0, step=0.01)
        o_concl = st.text_input("Original conclusion (optional)", "")
        if intervals is not None and (ref_hr > 0 or any(v > 0 for v in o_vals.values()) or any(v != 0 for v in o_ax.values()) or o_rv5 > 0 or o_sv1 > 0):
            sys_map = {"P duration": intervals["p_dur"], "PR interval": intervals["pr"], "QRS duration": intervals["qrs"],
                       "T duration": intervals["t_dur"], "QT interval": intervals["qt"], "QTc interval": intervals["qtc"]}
            rows = []
            if ref_hr > 0:
                d = meas["mean_hr"] - int(ref_hr)
                rows.append({"Parameter": "Heart rate (bpm)", "System": meas["mean_hr"], "Original": int(ref_hr), "Difference": d,
                             "Match": "YES" if abs(d) <= 5 else "NO"})
            for name, orig in o_vals.items():
                if orig > 0:
                    sv = sys_map[name]
                    if sv is None:
                        rows.append({"Parameter": name + " (ms)", "System": "not measured", "Original": int(orig), "Difference": "-", "Match": "-"})
                    else:
                        d = sv - orig
                        rows.append({"Parameter": name + " (ms)", "System": round(sv), "Original": int(orig), "Difference": round(d),
                                     "Match": "YES" if abs(d) <= max(20, 0.15 * orig) else "NO"})
            for name, key in (("P axis", "p_axis"), ("QRS axis", "qrs_axis"), ("T axis", "t_axis")):
                orig = o_ax[name]
                if orig != 0:
                    sv = intervals.get(key)
                    if sv is None:
                        rows.append({"Parameter": name + " (deg)", "System": "not measured", "Original": round(orig, 1), "Difference": "-", "Match": "-"})
                    else:
                        d = (sv - orig + 180.0) % 360.0 - 180.0
                        rows.append({"Parameter": name + " (deg)", "System": round(sv), "Original": round(orig, 1), "Difference": round(d),
                                     "Match": "YES" if abs(d) <= 20 else "NO"})
            for name, key, orig in (("RV5 (mV)", "rv5", o_rv5), ("SV1 (mV)", "sv1", o_sv1)):
                if orig > 0:
                    sv = intervals.get(key)
                    if sv is None:
                        rows.append({"Parameter": name, "System": "not measured", "Original": orig, "Difference": "-", "Match": "-"})
                    else:
                        d = sv - orig
                        rows.append({"Parameter": name, "System": round(sv, 2), "Original": orig, "Difference": round(d, 2),
                                     "Match": "YES" if abs(d) <= max(0.2, 0.15 * orig) else "NO"})
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.caption("Match = heart rate within 5 BPM, intervals within 20 ms or 15%, axes within 20 degrees, RV5/SV1 within 0.2 mV or 15%. "
                       "All of these are approximate when read from a picture.")
        if o_concl.strip():
            st.markdown(f"**Original conclusion:** {o_concl.strip()}")
        if ref_file is not None:
            try:
                ref_df = pd.read_csv(ref_file)
            except Exception:
                st.error("Could not read that file as CSV.")
                return
            ref_t, ref_l, skipped, err = load_reference_annotations(ref_df, ref_fs)
            if err:
                st.error(err)
            elif len(ref_t) == 0:
                st.error("No usable labelled beats were found in that file.")
            else:
                pairs = match_to_reference(times, ref_t - offset, tol)
                if not pairs:
                    st.warning("No system beat lines up with the reference beats. Check the time offset and sampling rate.")
                else:
                    ri = np.array([p[0] for p in pairs])
                    pi = np.array([p[1] for p in pairs])
                    q1, q2, q3 = st.columns(3)
                    q1.metric("Reference beats matched", f"{len(pairs)} / {len(ref_t)}", f"{100.0 * len(pairs) / len(ref_t):.0f}% found", delta_color="off")
                    q2.metric("Extra beats found by system", f"{len(times) - len(pairs)}")
                    q3.metric("Labels skipped in file", f"{skipped}")
                    _show_agreement(ref_l[ri], np.asarray(y_pred)[pi])


bundle = get_model_bundle()
model, model_acc, y_test, y_test_pred = bundle["model"], bundle["acc"], bundle["y_test"], bundle["y_pred"]

# ----------------------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------------------
PATIENT_RECORDS = ["100","101","102","103","104","105","106","107","108","109","111","112","113","114","115","116","117","118","119","121","122","123","124","200","201","202","203","205","207","208","209","210","212","213","214","215","217","219","220","221","222","223","228","230","231","232","233","234"]
st.sidebar.header("Patient ID (required to start)")
p_id_sel = st.sidebar.selectbox("Select Patient ID / Record No.:", ["-- Select --"] + PATIENT_RECORDS, help="Monitoring starts only after a Patient ID is selected.")
patient_ready = p_id_sel != "-- Select --"
p_id = p_id_sel if patient_ready else ""

st.sidebar.header("1. Choose ECG Input Source")
input_mode = st.sidebar.radio("Select Data Source:", ["MIT-BIH Online Dataset", "Offline CSV File Upload", "ECG Graph Image Upload"])
st.sidebar.success(f"Accuracy on unseen patients: **{model_acc * 100:.1f}%**")
st.sidebar.caption("Measured on records the test model never saw during learning.")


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
reviewer = ""
remarks = ""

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
        st.warning("Monitor on STANDBY. Select the Patient ID in the sidebar to start the ECG analysis.")

    fs = 360
    cleaned_ecg, r_peaks, X_patient, y_true = None, None, None, None
    twelve_lead = None
    data_ready = False
    source_label, source_kind = "", "mitbih"

    if input_mode == "MIT-BIH Online Dataset":
        selected_record = p_id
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
                csv_fs_in = fs
                raw_csv = df_csv[ecg_col].dropna().values.astype(float)
                cleaned_ecg, r_peaks, X_patient = analyze_custom_signal(resample_to_360(raw_csv, csv_fs_in), fs=360)
                fs = 360
                source_label = f"Offline CSV - {uploaded_csv.name} (column {ecg_col}, {csv_fs_in} Hz resampled to 360 Hz)"
                source_kind = "csv"
                data_ready = True
            else:
                st.error("No numeric columns were found in this CSV file.")
        elif patient_ready:
            st.info("Upload a CSV file above (or click Download Sample Offline CSV in the sidebar).")

    elif "Image" in input_mode:
        uploaded_img = st.file_uploader("Upload ECG Strip Image (PNG/JPG):", type=["png", "jpg", "jpeg"])
        paper_speed = st.sidebar.selectbox("Paper speed (mm/s):", [25, 50], help="25 mm/s is the standard ECG paper speed.")
        gain = st.sidebar.selectbox("Gain (mm/mV):", [10, 20, 5], help="10 mm/mV is standard (printed at the bottom of most ECGs).")
        row_mode = st.sidebar.selectbox("Row to analyse:", ["Auto (bottom rhythm strip)", "Whole image", "Manual rows"])
        man_rows = (60, 80)
        if row_mode == "Manual rows":
            man_rows = st.sidebar.slider("Rows to analyse (% of image height):", 0, 100, (60, 80))
        img_duration = st.sidebar.slider("Strip length if no grid is detected (seconds):", 5, 30, 10)
        if uploaded_img is not None and patient_ready:
            img_bytes = uploaded_img.getvalue()
            st.image(img_bytes, caption="Uploaded ECG Image", use_container_width=True)
            try:
                dig = digitize_ecg_image(io.BytesIO(img_bytes), paper_speed, row_mode, man_rows, img_duration, fs, gain)
            except Exception as ex:
                st.error(f"Could not read the ECG trace from this image: {ex}")
                st.stop()
            st.image(dig["crop"], caption="Strip being analysed - check that it is the row you want", use_container_width=True)
            st.info(dig["note"])
            twelve_lead = dig.get("twelve")
            cleaned_ecg, r_peaks, X_patient = analyze_custom_signal(dig["signal"], fs=fs)
            source_label = f"ECG image - {uploaded_img.name} ({dig['label']})"
            source_kind = "image"
            data_ready = True
        elif patient_ready:
            st.info("Upload a clear ECG graph image (PNG/JPG) above to digitize and detect arrhythmias.")

    if not data_ready:
        status_txt = "NO PATIENT - SELECT ID" if not patient_ready else "WAITING FOR SIGNAL"
        render_html(f"""
        <div style="background:#475569;color:#fff;padding:12px 20px;border-radius:8px;font-size:18px;font-weight:bold;letter-spacing:0.5px;margin-bottom:10px;">
          STANDBY: {status_txt} - NO ECG DATA BEING ANALYSED
        </div>
        """)
        z1, z2, z3, z4 = st.columns(4)
        z1.metric("Average Heart Rate", "0 BPM")
        z2.metric("Normal Beats (N)", "0 beats")
        z3.metric("Abnormal Beats", "0 beats")
        z4.metric("Unseen-Patient Accuracy", f"{model_acc * 100:.1f}%")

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
        sqi_label, sqi_note = signal_quality(r_peaks, fs, X_patient)
        if sqi_note:
            assess["notes"].append(sqi_note)
        mean_rr_s = meas["mean_rr_ms"] / 1000.0
        intervals = compute_intervals(cleaned_ecg, r_peaks, fs, y_pred == NORMAL_LABEL, mean_rr_s)
        if twelve_lead:
            intervals.update(twelve_lead)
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
        c4.metric("Unseen-Patient Accuracy", f"{model_acc * 100:.1f}%")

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
        st.caption(f"Signal quality: {sqi_label}")

        st.subheader("Machine-Style Interval Report")
        iv_lines = interval_lines(meas, intervals)
        iv_left = "<br>".join(f"{e(a)}: {e(b)}" for a, b in iv_lines[:6])
        iv_mid = "<br>".join(f"{e(a)}: {e(b)}" for a, b in iv_lines[6:])
        iv_concl = "<br>".join(f"{i}. {e(c)}" for i, c in enumerate(conclusion_lines(assess), 1))
        render_html(f"""
        <div style="border:1px solid #94a3b8;border-radius:6px;padding:12px 20px;background:#f8fafc;color:#0f172a;font-size:15px;line-height:1.7;display:flex;gap:48px;flex-wrap:wrap;">
          <div>{iv_left}</div>
          <div>{iv_mid}</div>
          <div><b>Conclusion</b><br>{iv_concl}</div>
        </div>
        """)
        st.caption("Intervals are estimated from this single lead (median of normal beats, QTc by Bazett)"
                   + (" and from a picture, so treat them as approximate. " if source_kind == "image" else ". ")
                   + ("Axes and RV5/SV1 are read from the 12 lead traces in the picture and are approximate (a P axis is shown only when the P waves are large enough to measure)."
                      if twelve_lead else "Axes and RV5/SV1 need a 12-lead picture."))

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

        render_validation(y_pred, r_peaks, fs, y_true, meas, intervals)

        # ---------------- exports ----------------
        st.subheader("Reports & Export")
        summary_df = build_summary_df(rid, hospital_name, patient, source_label, ts, meas, assess, n_beats, anomaly_count, intervals)
        svg = build_strip_svg(cleaned_ecg, r_peaks, y_pred, fs)
        report_html = build_report_html(rid, hospital_name, patient, source_label, ts, meas, assess, counts_df, abn_view, svg, model_acc, n_beats, anomaly_count, intervals)

        d1, d2, d3 = st.columns(3)
        d1.download_button("Download Beat-by-Beat CSV", data=beat_df.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"{rid}_beats.csv", mime="text/csv")
        d2.download_button("Download Clinical Summary CSV", data=summary_df.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"{rid}_summary.csv", mime="text/csv")
        d3.download_button("Download Printable Report (HTML)", data=report_html.encode("utf-8"),
                           file_name=f"{rid}_report.html", mime="text/html")
        st.caption("Open the HTML report in a browser and use Print > Save as PDF for a hospital-style PDF copy.")

        st.subheader("Patient Copy (plain-language report)")
        st.caption("Written in simple words for the patient. Print it and the doctor can sign and write remarks by hand.")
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
    st.info(f"Honest test: the evaluation model learned from {len(DS_TRAIN)} patients and was tested on {len(DS_TEST)} DIFFERENT patients "
            f"({len(y_test):,} beats), giving {model_acc * 100:.1f}% accuracy. The model used on the Live ECG Monitor is retrained on all 48 records.")
    st.subheader("1. Basis of Classification: ECG Feature Importance")
    imp = model.feature_importances_
    grouped = list(imp[:len(FEATURE_NAMES) - 1]) + [float(np.sum(imp[len(FEATURE_NAMES) - 1:]))]
    fi_df = pd.DataFrame({"ECG Feature": FEATURE_NAMES, "Importance (%)": np.round(np.array(grouped) * 100, 2)}).sort_values("Importance (%)", ascending=True)
    fig_fi = px.bar(fi_df, x="Importance (%)", y="ECG Feature", orientation="h", text="Importance (%)", color="Importance (%)", color_continuous_scale="Teal")
    fig_fi.update_layout(height=420, showlegend=False)
    st.plotly_chart(fig_fi, use_container_width=True)

    st.subheader("2. Confusion Matrix (unseen test patients)")
    labels_sorted = sorted(set(y_test) | set(y_test_pred))
    cm = confusion_matrix(y_test, y_test_pred, labels=labels_sorted)
    st.plotly_chart(px.imshow(cm, text_auto=True, x=labels_sorted, y=labels_sorted, color_continuous_scale="Blues"), use_container_width=True)

    st.subheader("3. Classification Report (Precision, Recall, F1-Score)")
    st.dataframe(pd.DataFrame(classification_report(y_test, y_test_pred, output_dict=True, zero_division=0)).transpose().round(3), use_container_width=True)

    st.subheader("4. Accuracy on Each Unseen Test Record")
    st.dataframe(bundle["per_record"], use_container_width=True, hide_index=True)
    st.caption(f"Records loaded: {bundle['n_loaded']} of 48 | first {bundle['train_seconds']} s of each record used | failed downloads: {', '.join(bundle['failed']) or 'none'}")