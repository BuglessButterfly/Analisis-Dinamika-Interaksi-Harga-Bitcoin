# app.py
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from scipy.integrate import odeint
from scipy.optimize import minimize

# =========================
# Config
# =========================
st.set_page_config(page_title="Lotka–Volterra (Bitcoin)", layout="wide")
try:
    plt.style.use("seaborn-v0_8")
except Exception:
    pass

# =========================
# Model (stabil)
# =========================
def lotka_volterra(z, t, alpha, beta, gamma, delta):
    x, y = z
    # clip longgar agar trial terasa berubah & tetap aman
    x = np.clip(x, 0.0, 20.0)
    y = np.clip(y, 0.0, 20.0)
    dxdt = alpha * x - beta * x * y
    dydt = delta * x * y - gamma * y
    return [dxdt, dydt]

def ode_solve(x0, y0, t, params):
    alpha, beta, gamma, delta = params
    sol = odeint(
        lotka_volterra,
        [x0, y0],
        t,
        args=(alpha, beta, gamma, delta),
        mxstep=5000,
        rtol=1e-6,
        atol=1e-8,
    )
    return sol

# =========================
# Cleaning
# =========================
def clean_price(x):
    if pd.isna(x) or x == "-":
        return np.nan
    return float(str(x).replace("$", "").replace(",", "").strip())

def clean_volume(x):
    if pd.isna(x) or x == "-":
        return np.nan
    x = str(x).strip()
    if x.endswith("K"):
        return float(x.replace("K", "").replace(",", "")) * 1_000
    if x.endswith("M"):
        return float(x.replace("M", "").replace(",", "")) * 1_000_000
    if x.endswith("B"):
        return float(x.replace("B", "").replace(",", "")) * 1_000_000_000
    try:
        return float(x.replace(",", ""))
    except Exception:
        return np.nan

@st.cache_data(show_spinner=False)
def load_and_preprocess(csv_bytes: bytes) -> pd.DataFrame:
    df = pd.read_csv(pd.io.common.BytesIO(csv_bytes))
    df.columns = df.columns.str.strip()

    required_cols = ["Date", "Price", "Vol."]
    for c in required_cols:
        if c not in df.columns:
            raise ValueError(f"Kolom wajib '{c}' tidak ada. Kolom tersedia: {list(df.columns)}")

    df["Price"] = df["Price"].apply(clean_price)
    df["Vol."] = df["Vol."].apply(clean_volume)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    df = df.dropna(subset=["Date", "Price", "Vol."]).copy()
    df = df.sort_values("Date").reset_index(drop=True)

    if len(df) < 2:
        raise ValueError("Data terlalu sedikit (minimal 2 baris).")

    df["Price_norm"] = df["Price"] / df["Price"].max()
    df["Vol_norm"] = df["Vol."] / df["Vol."].max()
    return df

def build_time_axis(df: pd.DataFrame) -> np.ndarray:
    t = (df["Date"] - df["Date"].iloc[0]).dt.days.values.astype(float)
    if np.any(np.diff(t) <= 0):
        t = np.arange(len(df), dtype=float)
    return t

def simulate(df: pd.DataFrame, t: np.ndarray, params):
    x0 = float(df["Price_norm"].iloc[0])
    y0 = float(df["Vol_norm"].iloc[0])
    return ode_solve(x0, y0, t, params)

# =========================
# Fast optimization helpers
# =========================
def downsample_for_optim(df, t, max_points=300):
    """Ambil maksimal max_points titik agar optimasi cepat."""
    n = len(df)
    if n <= max_points:
        return df.copy(), t.copy()
    idx = np.linspace(0, n - 1, max_points).astype(int)
    df_s = df.iloc[idx].reset_index(drop=True)
    t_s = t[idx].astype(float)
    # pastikan t dimulai dari 0
    t_s = t_s - t_s[0]
    return df_s, t_s

def objective_factory(df: pd.DataFrame, t: np.ndarray, time_budget_sec=25.0):
    x_data = df["Price_norm"].values.astype(float)
    y_data = df["Vol_norm"].values.astype(float)
    x0, y0 = float(x_data[0]), float(y_data[0])

    start_time = time.time()

    def obj(params):
        # time budget guard: kalau kelamaan, kembalikan penalti besar
        if (time.time() - start_time) > time_budget_sec:
            return 1e9

        if min(params) <= 0:
            return 1e9

        sol = ode_solve(x0, y0, t, params)
        if np.any(~np.isfinite(sol)) or np.any(sol < 0):
            return 1e9

        x_hat, y_hat = sol[:, 0], sol[:, 1]
        mse_x = np.mean((x_data - x_hat) ** 2)
        mse_y = np.mean((y_data - y_hat) ** 2)
        return mse_x + mse_y

    return obj

# =========================
# UI
# =========================
st.title("Analisis Dinamika Interaksi Harga Bitcoin (Close) dan Volume Transaksi Harian Menggunakan Model Lotka–Volterra)")
st.caption("Upload → Trial (opsional) → Optimasi → Hasil (overlay, phase portrait, orbit).")

with st.sidebar:
    st.header("1) Upload Data")
    uploaded = st.file_uploader("Upload Bitcoin History.csv", type=["csv"])

    st.divider()
    st.header("2) Trial (Manual) – opsional")
    st.caption(
        "Bagian ini untuk simulasi awal (trial) agar kamu bisa melihat pengaruh parameter "
        "Lotka–Volterra terhadap bentuk kurva simulasi. Tidak wajib untuk hasil akhir."
    )

    alpha_t = st.slider(
        "alpha (α) – laju pertumbuhan Harga (X)",
        0.01, 5.0, 0.50, 0.01,
        help="Semakin besar α, Harga simulasi cenderung naik lebih cepat (jika pengaruh Y kecil)."
    )
    beta_t = st.slider(
        "beta (β) – kekuatan interaksi X–Y yang menekan X",
        0.01, 5.0, 0.50, 0.01,
        help="Semakin besar β, interaksi dengan Volume (Y) makin kuat memengaruhi/menurunkan Harga (X)."
    )
    gamma_t = st.slider(
        "gamma (γ) – laju penurunan Volume (Y)",
        0.01, 5.0, 0.50, 0.01,
        help="Semakin besar γ, Volume simulasi cenderung turun lebih cepat saat tidak didukung X."
    )
    delta_t = st.slider(
        "delta (δ) – pertumbuhan Y akibat interaksi X–Y",
        0.01, 5.0, 0.50, 0.01,
        help="Semakin besar δ, kenaikan Harga (X) cenderung memicu kenaikan Volume (Y) lebih kuat."
    )

    st.divider()
    st.header("3) Optimasi (WAJIB untuk hasil akhir)")
    st.caption(
        "Bagian ini mencari parameter terbaik (α, β, γ, δ) secara otomatis agar simulasi mendekati data asli. "
        "Untuk mempercepat proses, optimasi memakai data yang di-downsample."
    )

    maxiter = st.slider(
        "Max iter – batas langkah optimasi",
        100, 2000, 600, 50,
        help="Lebih besar = bisa lebih akurat tapi lebih lama. Lebih kecil = lebih cepat tapi bisa belum optimal."
    )

    opt_points = st.slider(
        "Titik optimasi – jumlah data yang dipakai saat optimasi",
        100, 600, 300, 50,
        help="Lebih kecil = lebih cepat. Lebih besar = lebih akurat tapi lebih lama."
    )

    run_opt = st.button(
        "Jalankan Optimasi",
        type="primary",
        help="Klik untuk memulai pencarian parameter optimal. Hasil akhir (overlay, phase portrait, orbit) memakai parameter ini."
    )

if uploaded is None:
    st.info("Upload CSV dulu untuk mulai.")
    st.stop()

# Load
try:
    df_full = load_and_preprocess(uploaded.getvalue())
except Exception as e:
    st.error(f"Gagal load/preprocess: {e}")
    st.stop()

# Filter date range
min_d = df_full["Date"].min().date()
max_d = df_full["Date"].max().date()
date_range = st.sidebar.slider("Pilih rentang tanggal", min_value=min_d, max_value=max_d, value=(min_d, max_d))
df = df_full[(df_full["Date"].dt.date >= date_range[0]) & (df_full["Date"].dt.date <= date_range[1])].reset_index(drop=True)

if len(df) < 2:
    st.error("Rentang tanggal menghasilkan data < 2 baris.")
    st.stop()

t = build_time_axis(df)
x_data = df["Price_norm"].values.astype(float)
y_data = df["Vol_norm"].values.astype(float)

# Reset opt cache jika data berubah
data_signature = (len(df), str(df["Date"].iloc[0].date()), str(df["Date"].iloc[-1].date()), int(opt_points), int(maxiter))
if st.session_state.get("data_signature") != data_signature:
    st.session_state["data_signature"] = data_signature
    st.session_state.pop("opt_res", None)

# KPI
k1, k2, k3, k4 = st.columns(4)
k1.metric("Jumlah data", f"{len(df)}")
k2.metric("Tanggal awal", f"{df['Date'].iloc[0].date()}")
k3.metric("Tanggal akhir", f"{df['Date'].iloc[-1].date()}")
k4.metric("Durasi (hari)", f"{int(t[-1])}")

tabs = st.tabs(["Data", "Trial", "Hasil (Optimasi)"])

# ===== Data tab
with tabs[0]:
    st.subheader("Data Asli (Normalized)")
    st.dataframe(df.head(12), width="stretch")

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(df["Date"], x_data, label="Harga (X) asli [norm]")
    ax.plot(df["Date"], y_data, label="Volume (Y) asli [norm]")
    ax.set_title("Data Asli (Normalized)")
    ax.set_xlabel("Tanggal")
    ax.set_ylabel("Nilai Normalisasi")
    ax.grid(True)
    ax.legend(loc="upper right")
    st.pyplot(fig)
    plt.close(fig)

# ===== Trial tab
with tabs[1]:
    st.subheader("Simulasi Trial (Manual)")
    params_trial = (float(alpha_t), float(beta_t), float(gamma_t), float(delta_t))
    st.write("Trial params:", params_trial)

    trial_sol = simulate(df, t, params_trial)
    st.write("Max X_trial:", float(np.nanmax(trial_sol[:, 0])), "| Max Y_trial:", float(np.nanmax(trial_sol[:, 1])))

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(t, x_data, "--", label="Harga asli (X)")
    ax.plot(t, trial_sol[:, 0], label="Harga trial (X)")
    ax.plot(t, y_data, "--", label="Volume asli (Y)")
    ax.plot(t, trial_sol[:, 1], label="Volume trial (Y)")
    ax.set_title("Overlay: Data Asli vs Trial")
    ax.set_xlabel("Hari sejak awal")
    ax.set_ylabel("Nilai Normalisasi")
    ax.grid(True)
    ax.legend(loc="upper right")
    st.pyplot(fig)
    plt.close(fig)

# ===== Optimasi tab
with tabs[2]:
    st.subheader("Hasil Optimasi + Validasi (Sesuai Modul)")

    if not run_opt and "opt_res" not in st.session_state:
        st.info("Klik **Jalankan Optimasi** di sidebar.")
        st.stop()

    if run_opt or "opt_res" not in st.session_state:
        # downsample utk optimasi
        df_opt, t_opt = downsample_for_optim(df, t, max_points=int(opt_points))

        status_box = st.empty()
        status_box.info(f"Optimasi berjalan (data optimasi: {len(df_opt)} titik) ...")

        with st.spinner("Sedang menghitung parameter optimal..."):
            obj = objective_factory(df_opt, t_opt, time_budget_sec=25.0)
            x0_init = np.array([alpha_t, beta_t, gamma_t, delta_t], dtype=float)

            # Powell biasanya lebih stabil di problem nonlinier seperti ini
            res = minimize(
                fun=obj,
                x0=x0_init,
                method="Powell",
                bounds=[(0.01, 5)] * 4,
                options={"maxiter": int(maxiter), "xtol": 1e-3, "ftol": 1e-3},
            )

        st.session_state["opt_res"] = res
        status_box.success("Optimasi selesai. Scroll ke bawah untuk hasil.")

    res = st.session_state["opt_res"]

    st.write("Status:", "✅ Success" if res.success else "⚠️ Not fully converged")
    st.code(str(res.message))
    st.write("Parameter optimal [alpha, beta, gamma, delta]:", res.x)
    st.write("Loss akhir:", float(res.fun))

    # Simulasi optimal pada DATA PENUH (bukan downsample)
    sol = simulate(df, t, res.x)
    x_sim, y_sim = sol[:, 0], sol[:, 1]

    rmse_x = float(np.sqrt(np.mean((x_data - x_sim) ** 2)))
    rmse_y = float(np.sqrt(np.mean((y_data - y_sim) ** 2)))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("RMSE Harga (X)", f"{rmse_x:.4f}")
    m2.metric("RMSE Volume (Y)", f"{rmse_y:.4f}")
    m3.metric("alpha", f"{res.x[0]:.4f}")
    m4.metric("gamma", f"{res.x[2]:.4f}")

    # Overlay final
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(t, x_data, "--", label="Harga asli (X)")
    ax.plot(t, x_sim, label="Harga simulasi (X)")
    ax.plot(t, y_data, "--", label="Volume asli (Y)")
    ax.plot(t, y_sim, label="Volume simulasi (Y)")
    ax.set_title("Validasi Time Series: Data Asli vs Simulasi (Optimal)")
    ax.set_xlabel("Hari sejak awal")
    ax.set_ylabel("Nilai Normalisasi")
    ax.grid(True)
    ax.legend(loc="upper right")
    st.pyplot(fig)
    plt.close(fig)

    # Phase portrait + equilibrium
    alpha, beta, gamma, delta = res.x
    x_eq = gamma / delta
    y_eq = alpha / beta

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.plot(x_sim, y_sim, label="Lintasan (simulasi)")
    ax.scatter([x_eq], [y_eq], marker="x", s=150, label="Equilibrium (x*, y*)")
    ax.set_title("Phase Portrait Lotka–Volterra (Optimal)")
    ax.set_xlabel("Harga (X) [norm]")
    ax.set_ylabel("Volume (Y) [norm]")
    ax.grid(True)
    ax.legend(loc="upper right")
    st.pyplot(fig)
    plt.close(fig)

    st.write("Titik keseimbangan:")
    st.write(f"x* = {x_eq:.6f}, y* = {y_eq:.6f}")

    # Orbit analysis
    dist = np.sqrt((x_sim - x_eq) ** 2 + (y_sim - y_eq) ** 2)
    first = float(np.mean(dist[: max(10, len(dist) // 10)]))
    last = float(np.mean(dist[-max(10, len(dist) // 10):]))
    ratio = (last / first) if first > 0 else np.nan

    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(t, dist)
    ax.set_title("Jarak ke Titik Keseimbangan |z(t) - z*|")
    ax.set_xlabel("Hari sejak awal")
    ax.set_ylabel("Distance")
    ax.grid(True)
    st.pyplot(fig)
    plt.close(fig)

    if np.isfinite(ratio):
        if ratio < 0.85:
            orbit_text = "SPIRAL menuju keseimbangan (stabil)."
        elif ratio > 1.15:
            orbit_text = "DIVERGEN menjauhi keseimbangan (tidak stabil)."
        else:
            orbit_text = "Cenderung ORBIT TERTUTUP / osilasi stabil."
    else:
        orbit_text = "Tidak cukup info untuk menyimpulkan orbit."

    st.success(f"Kesimpulan orbit: {orbit_text}")