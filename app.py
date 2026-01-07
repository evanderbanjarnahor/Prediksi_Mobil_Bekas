import streamlit as st
import pandas as pd
import joblib
from babel.numbers import format_currency

st.set_page_config(page_title="Prediksi Harga Mobil Bekas", layout="centered")
st.title("Aplikasi Prediksi Harga Mobil Bekas")

@st.cache_resource
def load_assets():
    model = joblib.load("models/model.pkl")
    feature_columns = joblib.load("models/feature_columns.pkl")

    kategori_opts = joblib.load("models/kategori_options.pkl")
    warna_opts = joblib.load("models/warna_options.pkl")
    lokasi_opts = joblib.load("models/lokasi_options.pkl")

    tipe_map = joblib.load("models/tipe_map.pkl")
    return model, feature_columns, kategori_opts, warna_opts, lokasi_opts, tipe_map

try:
    model, feature_columns, kategori_opts, warna_opts, lokasi_opts, tipe_map = load_assets()
except Exception as e:
    st.error(f"Gagal load assets: {e}")
    st.stop()

st.markdown("Masukkan detail mobil untuk mendapatkan estimasi harga.")

with st.form("prediction_form"):
    st.subheader("Input Data Mobil")

    # Tipe dalam bentuk teks (dropdown)
    tipe_label = st.selectbox("Tipe Mobil", tipe_map["tipe_label"].tolist())

    col1, col2 = st.columns(2)
    with col1:
        tahun = st.number_input("Tahun", min_value=1980, max_value=2035, value=2018, step=1)
        transmisi_text = st.selectbox("Transmisi", ["Manual", "Automatic"])
        kilometer = st.number_input("Kilometer", min_value=0.0, value=60000.0, step=1000.0)

    with col2:
        kategori = st.selectbox("Kategori (Merek)", kategori_opts)
        warna = st.selectbox("Warna", warna_opts)
        lokasi = st.selectbox("Lokasi", lokasi_opts)

    submit = st.form_submit_button("Prediksi")

if submit:
    try:
        # Encode transmisi sesuai training Anda: Manual=1, selain itu=0
        transmisi = 1 if transmisi_text == "Manual" else 0

        # Buat vektor fitur 1 baris (semua nol)
        row = pd.DataFrame([{col: 0 for col in feature_columns}])

        # Ambil tipe_code dari mapping
        tipe_code = int(tipe_map.loc[tipe_map["tipe_label"] == tipe_label, "tipe_code"].iloc[0])

        # Set fitur numerik utama
        row.loc[0, "tipe"] = tipe_code
        row.loc[0, "tahun"] = int(tahun)
        row.loc[0, "transmisi"] = int(transmisi)
        row.loc[0, "kilometer"] = float(kilometer)

        # Set one-hot (ingat ada baseline karena drop_first=True)
        if kategori != "(baseline)":
            col_kat = f"kategori_{kategori}"
            if col_kat in row.columns:
                row.loc[0, col_kat] = 1

        if warna != "(baseline)":
            col_wrn = f"warna_{warna}"
            if col_wrn in row.columns:
                row.loc[0, col_wrn] = 1

        if lokasi != "(baseline)":
            col_lok = f"lokasi_{lokasi}"
            if col_lok in row.columns:
                row.loc[0, col_lok] = 1

        # Prediksi
        pred = float(model.predict(row)[0])
        pred_idr = format_currency(pred, "IDR", locale="id_ID")

        st.success("Prediksi berhasil")
        st.metric("Estimasi Harga", pred_idr)

        with st.expander("Detail vektor fitur (debug)"):
            st.dataframe(row)

    except Exception as e:
        st.error(f"Terjadi kesalahan saat prediksi: {e}")
