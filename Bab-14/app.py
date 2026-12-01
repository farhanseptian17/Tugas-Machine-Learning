# app.py
# Jalankan dengan: streamlit run app.py
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import streamlit as st

st.set_page_config(page_title="Prediksi Penyakit Ginjal Kronis", page_icon="🩺", layout="wide")

NUM_COLS = ["age", "bp", "sg", "al", "su", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc"]
CAT_COLS = ["rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"]

# Path absolut berdasarkan lokasi app.py, bukan working directory
MODEL_PATH = Path(__file__).resolve().parent / "model_ckd.pkl"

# ---------------------------------------------------------------- Style
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
  --ink: #12303A;
  --muted: #5B7480;
  --bg: #F3F7F8;
  --card: #FFFFFF;
  --line: #DCE6EA;
  --accent: #0F766E;
  --accent-soft: #E3F3F1;
  --high: #B42318;
  --high-soft: #FDECEA;
  --low: #157F4B;
  --low-soft: #E4F5EC;
}

html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
  background: var(--bg) !important;
  font-family: 'Plus Jakarta Sans', system-ui, sans-serif !important;
  color: var(--ink);
}
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1080px; padding-top: 2.5rem; padding-bottom: 4rem; }

/* Header */
.app-title {
  font-size: clamp(1.9rem, 4vw, 2.6rem);
  font-weight: 800;
  letter-spacing: -0.03em;
  line-height: 1.1;
  margin: 0 0 .6rem 0;
  color: var(--ink);
}
.app-sub { color: var(--muted); font-size: 1.02rem; max-width: 60ch; line-height: 1.6; margin: 0 0 1.8rem 0; }

/* Kartu input */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--card);
  border: 1px solid var(--line) !important;
  border-radius: 18px !important;
  box-shadow: 0 1px 2px rgba(18, 48, 58, .04);
}
.card-head { font-size: 1.08rem; font-weight: 700; margin: 0; color: var(--ink); }
.card-note { font-size: .88rem; color: var(--muted); margin: .15rem 0 .9rem 0; }

/* Label dan input */
label, [data-testid="stWidgetLabel"] p {
  color: var(--ink) !important;
  font-weight: 600 !important;
  font-size: .86rem !important;
}
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="base-input"] {
  background: #F7FAFB !important;
  border-radius: 10px !important;
  border-color: var(--line) !important;
  color: var(--ink) !important;
}
[data-baseweb="input"]:focus-within, [data-baseweb="select"]:focus-within > div {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 3px var(--accent-soft) !important;
}
input { color: var(--ink) !important; }

/* Tombol */
.stButton > button, [data-testid="stFormSubmitButton"] > button {
  background: var(--accent);
  color: #fff;
  border: 0;
  border-radius: 12px;
  padding: .75rem 1.6rem;
  font-weight: 700;
  font-size: 1rem;
  transition: background .15s ease, transform .1s ease;
}
.stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
  background: #0B5F59; color: #fff; border: 0;
}
.stButton > button:active, [data-testid="stFormSubmitButton"] > button:active { transform: scale(.98); }
.stButton > button:focus-visible, [data-testid="stFormSubmitButton"] > button:focus-visible {
  outline: 3px solid var(--accent-soft); outline-offset: 2px;
}

/* Hasil */
.result {
  display: flex; gap: 2rem; align-items: center; flex-wrap: wrap;
  background: var(--card);
  border: 1px solid var(--line);
  border-left: 8px solid var(--c);
  border-radius: 18px;
  padding: 1.6rem 1.8rem;
  margin-top: 1.4rem;
}
.ring {
  width: 168px; height: 168px; border-radius: 50%; flex: none;
  background: conic-gradient(var(--c) calc(var(--p) * 1%), #E4ECEF 0);
  display: grid; place-items: center;
}
.ring-in {
  width: 128px; height: 128px; border-radius: 50%; background: #fff;
  display: flex; flex-direction: column; align-items: center; justify-content: center;
}
.ring-num { font-size: 2.1rem; font-weight: 800; letter-spacing: -0.03em; color: var(--c); line-height: 1; }
.ring-lbl { font-size: .72rem; color: var(--muted); margin-top: .3rem; }
.result-body { flex: 1; min-width: 240px; }
.badge {
  display: inline-block; padding: .3rem .8rem; border-radius: 999px;
  font-weight: 700; font-size: .85rem; background: var(--bg-soft); color: var(--c);
}
.result-title { font-size: 1.45rem; font-weight: 800; letter-spacing: -0.02em; margin: .7rem 0 .4rem 0; color: var(--ink); }
.result-text { color: var(--muted); line-height: 1.6; margin: 0; max-width: 56ch; }
.foot { color: var(--muted); font-size: .82rem; margin-top: 2rem; line-height: 1.6; max-width: 70ch; }

@media (max-width: 640px) {
  .result { padding: 1.2rem; }
  .ring { margin: 0 auto; }
}
@media (prefers-reduced-motion: reduce) {
  * { transition: none !important; }
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- Model
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan: {MODEL_PATH}. "
            "Pastikan model_ckd.pkl ada di repo GitHub, satu folder dengan app.py."
        )
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()
except Exception as e:
    st.error(
        "Model gagal dimuat, kemungkinan versi scikit-learn berbeda dengan saat training.\n\n"
        f"scikit-learn di server: {sklearn.__version__}\n\n"
        f"Detail: {type(e).__name__}: {e}"
    )
    st.stop()

# ---------------------------------------------------------------- Header
st.markdown(
    '<h1 class="app-title">Cek risiko penyakit ginjal kronis</h1>'
    '<p class="app-sub">Isi hasil pemeriksaan pasien, lalu hitung probabilitas CKD dari model '
    "machine learning. Nilai awal sudah diisi dengan nilai normal, ubah sesuai data pasien.</p>",
    unsafe_allow_html=True,
)


def card_header(title: str, note: str):
    st.markdown(
        f'<p class="card-head">{title}</p><p class="card-note">{note}</p>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------- Form
with st.form("form_pasien", border=False):
    with st.container(border=True):
        card_header("Profil dan tanda vital", "Riwayat penyakit dan kondisi umum pasien.")
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Usia (tahun)", 1, 100, 45)
        bp = c2.number_input("Tekanan darah (bp, mm/Hg)", 40, 200, 80)
        htn = c3.selectbox("Hipertensi (htn)", ["no", "yes"])
        dm = c1.selectbox("Diabetes melitus (dm)", ["no", "yes"])
        cad = c2.selectbox("Penyakit arteri koroner (cad)", ["no", "yes"])
        appet = c3.selectbox("Nafsu makan (appet)", ["good", "poor"])
        pe = c1.selectbox("Edema kaki (pe)", ["no", "yes"])
        ane = c2.selectbox("Anemia (ane)", ["no", "yes"])

    with st.container(border=True):
        card_header("Tes urine", "Hasil pemeriksaan urinalisis.")
        c1, c2, c3 = st.columns(3)
        sg = c1.select_slider("Specific gravity (sg)", options=[1.005, 1.010, 1.015, 1.020, 1.025], value=1.020)
        al = c2.select_slider("Albumin (al)", options=[0, 1, 2, 3, 4, 5], value=0)
        su = c3.select_slider("Gula urine (su)", options=[0, 1, 2, 3, 4, 5], value=0)
        rbc = c1.selectbox("Sel darah merah urine (rbc)", ["normal", "abnormal"])
        pc = c2.selectbox("Pus cell (pc)", ["normal", "abnormal"])
        pcc = c3.selectbox("Pus cell clumps (pcc)", ["notpresent", "present"])
        ba = c1.selectbox("Bakteri (ba)", ["notpresent", "present"])

    with st.container(border=True):
        card_header("Tes darah", "Hasil laboratorium darah.")
        c1, c2, c3 = st.columns(3)
        bgr = c1.number_input("Glukosa darah acak (bgr, mg/dl)", 20.0, 600.0, 120.0)
        bu = c2.number_input("Blood urea (bu, mg/dl)", 1.0, 400.0, 30.0)
        sc = c3.number_input("Serum creatinine (sc, mg/dl)", 0.1, 80.0, 1.0, step=0.1)
        sod = c1.number_input("Sodium (sod, mEq/L)", 90.0, 170.0, 140.0)
        pot = c2.number_input("Potassium (pot, mEq/L)", 2.0, 50.0, 4.5, step=0.1)
        hemo = c3.number_input("Hemoglobin (hemo, gms)", 3.0, 20.0, 14.5, step=0.1)
        pcv = c1.number_input("Packed cell volume (pcv)", 5.0, 60.0, 44.0)
        wc = c2.number_input("Sel darah putih (wc, cells/cumm)", 2000.0, 30000.0, 8000.0, step=100.0)
        rc = c3.number_input("Sel darah merah (rc, juta/cmm)", 1.0, 8.0, 5.0, step=0.1)

    submitted = st.form_submit_button("Hitung risiko", type="primary")

# ---------------------------------------------------------------- Prediksi
if submitted:
    # Nama kolom dan urutannya harus sama dengan data saat training
    data_baru = pd.DataFrame([{
        "age": age, "bp": bp, "sg": sg, "al": al, "su": su, "bgr": bgr, "bu": bu, "sc": sc,
        "sod": sod, "pot": pot, "hemo": hemo, "pcv": pcv, "wc": wc, "rc": rc,
        "rbc": rbc, "pc": pc, "pcc": pcc, "ba": ba, "htn": htn, "dm": dm,
        "cad": cad, "appet": appet, "pe": pe, "ane": ane,
    }])[NUM_COLS + CAT_COLS]

    prediksi = model.predict(data_baru)[0]
    probabilitas = float(model.predict_proba(data_baru)[0][1])

    if prediksi == 1:
        warna, warna_soft = "var(--high)", "var(--high-soft)"
        badge, judul = "Risiko tinggi", "Pasien berisiko tinggi CKD"
        teks = "Disarankan pemeriksaan lanjutan oleh dokter untuk memastikan kondisi ginjal."
    else:
        warna, warna_soft = "var(--low)", "var(--low-soft)"
        badge, judul = "Risiko rendah", "Pasien berisiko rendah CKD"
        teks = "Berdasarkan data yang dimasukkan, model tidak menemukan pola CKD. Tetap lakukan pemeriksaan rutin."

    st.markdown(
        f"""
<div class="result" style="--c:{warna}; --bg-soft:{warna_soft}; --p:{probabilitas * 100:.1f}">
  <div class="ring"><div class="ring-in">
    <span class="ring-num">{probabilitas:.0%}</span>
    <span class="ring-lbl">probabilitas CKD</span>
  </div></div>
  <div class="result-body">
    <span class="badge">{badge}</span>
    <p class="result-title">{judul}</p>
    <p class="result-text">{teks}</p>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

st.markdown(
    '<p class="foot">Aplikasi demonstrasi untuk tugas Machine Learning, bukan alat diagnosis medis. '
    "Konsultasikan hasil pemeriksaan dengan dokter.</p>",
    unsafe_allow_html=True,
)
