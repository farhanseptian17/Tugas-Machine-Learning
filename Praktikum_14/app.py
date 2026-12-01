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

st.title("🩺 Prediksi Risiko Penyakit Ginjal Kronis (CKD)")
st.caption(
    "Aplikasi demonstrasi untuk tugas Machine Learning. Bukan alat diagnosis medis. "
    "Konsultasikan hasil pemeriksaan Anda dengan dokter."
)

st.subheader("Data Pasien")
st.markdown("Nilai awal adalah nilai normal. Ubah sesuai data pasien.")

with st.expander("1. Profil dan tanda vital", expanded=True):
    c1, c2, c3 = st.columns(3)
    age = c1.number_input("Usia (tahun)", 1, 100, 45)
    bp = c2.number_input("Tekanan darah (bp, mm/Hg)", 40, 200, 80)
    htn = c3.selectbox("Hipertensi (htn)", ["no", "yes"])
    dm = c1.selectbox("Diabetes melitus (dm)", ["no", "yes"])
    cad = c2.selectbox("Penyakit arteri koroner (cad)", ["no", "yes"])
    appet = c3.selectbox("Nafsu makan (appet)", ["good", "poor"])
    pe = c1.selectbox("Edema kaki (pe)", ["no", "yes"])
    ane = c2.selectbox("Anemia (ane)", ["no", "yes"])

with st.expander("2. Tes urine", expanded=True):
    c1, c2, c3 = st.columns(3)
    sg = c1.select_slider("Specific gravity (sg)", options=[1.005, 1.010, 1.015, 1.020, 1.025], value=1.020)
    al = c2.select_slider("Albumin (al)", options=[0, 1, 2, 3, 4, 5], value=0)
    su = c3.select_slider("Gula urine (su)", options=[0, 1, 2, 3, 4, 5], value=0)
    rbc = c1.selectbox("Sel darah merah urine (rbc)", ["normal", "abnormal"])
    pc = c2.selectbox("Pus cell (pc)", ["normal", "abnormal"])
    pcc = c3.selectbox("Pus cell clumps (pcc)", ["notpresent", "present"])
    ba = c1.selectbox("Bakteri (ba)", ["notpresent", "present"])

with st.expander("3. Tes darah", expanded=True):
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

if st.button("Prediksi", type="primary"):
    # Nama kolom dan urutannya harus sama dengan data saat training
    data_baru = pd.DataFrame([{
        "age": age, "bp": bp, "sg": sg, "al": al, "su": su, "bgr": bgr, "bu": bu, "sc": sc,
        "sod": sod, "pot": pot, "hemo": hemo, "pcv": pcv, "wc": wc, "rc": rc,
        "rbc": rbc, "pc": pc, "pcc": pcc, "ba": ba, "htn": htn, "dm": dm,
        "cad": cad, "appet": appet, "pe": pe, "ane": ane,
    }])[NUM_COLS + CAT_COLS]

    prediksi = model.predict(data_baru)[0]
    probabilitas = model.predict_proba(data_baru)[0][1]

    st.divider()
    st.progress(float(probabilitas), text=f"Probabilitas CKD: {probabilitas:.1%}")
    if prediksi == 1:
        st.error(f"Risiko TINGGI penyakit ginjal kronis (probabilitas: {probabilitas:.1%}). "
                 "Disarankan pemeriksaan lanjutan oleh dokter.")
    else:
        st.success(f"Risiko RENDAH penyakit ginjal kronis (probabilitas CKD: {probabilitas:.1%}).")
