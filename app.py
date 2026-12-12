import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Simulator Penyusutan Mobil Bekas", layout="wide")
st.title("Simulasi Penyusutan Nilai Mobil Bekas dengan Metode Euler")
st.caption("Model: dV/dt = -k·V  |  V = nilai jual (% harga baru), t = usia mobil (tahun)")


# ======================================================================
# METODE EULER (implementasi manual, tanpa library solver PDB)
# ======================================================================
def model_decay(t, y, k):
    """Persamaan diferensial peluruhan: dV/dt = -k * V"""
    return -k * y


def euler_method(f, t0, y0, h, durasi, params):
    """
    Input  : waktu awal (t0), nilai awal (y0), step size (h),
             durasi simulasi, parameter model (tuple)
    Proses : loop iterasi  y_{n+1} = y_n + h * f(t_n, y_n)
    Output : array waktu dan array hasil prediksi
    """
    n = int(math.ceil(durasi / h - 1e-9))   # jumlah langkah (dibulatkan ke atas)
    t = np.zeros(n + 1)
    y = np.zeros(n + 1)
    t[0], y[0] = t0, y0
    for i in range(n):
        y[i + 1] = y[i] + h * f(t[i], y[i], *params)
        t[i + 1] = t[i] + h
    return t, y


# ======================================================================
# DATA ASLI (hasil olahan dari Kaggle CarDekho)
# ======================================================================
@st.cache_data
def load_data():
    return pd.read_csv(Path(__file__).parent / "dataset.csv")


df = load_data()
t_data = df["Waktu"].to_numpy(dtype=float)
y_data = df["Nilai"].to_numpy(dtype=float)
t0, y0_data = t_data[0], y_data[0]

# Estimasi k awal dengan regresi: ln V = ln V0 - k t  ->  slope = -k
k_regresi = float(-np.polyfit(t_data, np.log(y_data), 1)[0])


def hitung_mse(k, V0, h):
    """MSE antara data asli dan simulasi Euler (disamakan titik waktunya)."""
    ts, ys = euler_method(model_decay, t0, V0, h, t_data[-1] - t0, (k,))
    return float(np.mean((y_data - np.interp(t_data, ts, ys)) ** 2))


# ======================================================================
# INPUT PARAMETER (sidebar)
# ======================================================================
st.sidebar.header("Parameter Model")
k = st.sidebar.slider(
    "Laju penyusutan (k) per tahun", 0.001, 0.500,
    float(np.clip(round(k_regresi, 3), 0.001, 0.5)), 0.001, format="%.3f",
)
V0 = st.sidebar.number_input(
    "Nilai awal V0 (% harga baru)", min_value=1.0, max_value=200.0,
    value=float(round(y0_data, 2)), step=1.0,
)
h = st.sidebar.slider("Step size (h)", 0.1, 5.0, 1.0, 0.1)
ke_depan = st.sidebar.slider("Prediksi ke depan (tahun)", 0, 20, 0)
tampil_eksak = st.sidebar.checkbox("Tampilkan solusi eksak", value=True)

st.sidebar.markdown("---")
st.sidebar.write(f"Waktu awal t0 = **{t0:g}** tahun")
st.sidebar.write(f"k hasil regresi data = **{k_regresi:.3f}**")

# ======================================================================
# SIMULASI + METRIK ERROR
# ======================================================================
durasi = (t_data[-1] - t0) + ke_depan
t_sim, y_sim = euler_method(model_decay, t0, V0, h, durasi, (k,))

mse = hitung_mse(k, V0, h)

# k paling fit (grid search) untuk V0 dan h yang sedang dipilih
ks = np.linspace(0.005, 0.5, 100)
k_best = float(ks[int(np.argmin([hitung_mse(kk, V0, h) for kk in ks]))])

c1, c2, c3 = st.columns(3)
c1.metric("Mean Squared Error (MSE)", f"{mse:,.2f}")
c2.metric("RMSE (poin persen)", f"{math.sqrt(mse):,.2f}")
c3.metric("k paling fit (grid search)", f"{k_best:.3f}")

# ======================================================================
# GRAFIK: DATA ASLI vs SIMULASI EULER
# ======================================================================
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(t_data, y_data, "go-", label="Data Asli (Kaggle CarDekho)")
ax.plot(t_sim, y_sim, "r--o", markersize=4, label=f"Simulasi Euler (h={h})")
if tampil_eksak:
    ax.plot(t_sim, V0 * np.exp(-k * (t_sim - t0)), "b-", alpha=0.5, label="Solusi Eksak")
ax.set_xlabel("Usia mobil (tahun)")
ax.set_ylabel("Nilai jual (% harga baru)")
ax.set_title("Penyusutan Nilai Mobil Bekas")
ax.legend()
ax.grid(True)
st.pyplot(fig)

with st.expander("Lihat data"):
    st.dataframe(df)