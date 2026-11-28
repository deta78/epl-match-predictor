# EPL Match Predictor — Web Handoff Package

Paket ini berisi seluruh artefak model produksi dan modul inferensi yang siap dipindahkan ke folder proyek web baru (tanpa perlu membawa dataset Excel maupun notebook eksperimen).

## Isi Folder Ini

```text
web_handoff/
├── artifacts/
│   ├── poisson_no_odds.joblib     # Model Default (9 fitur — Tanpa Odds) untuk Python
│   ├── poisson_with_odds.joblib   # Model Opsional (12 fitur — Dengan Odds B365) untuk Python
│   ├── model_params.json          # Parameter lengkap kedua model (untuk JS/TS frontend tanpa Python)
│   └── teams_state.json           # Snapshot kondisi akhir 29 tim (20 tim aktif 2024/25)
├── predict.py                     # Modul inferensi Python siap pakai (FastAPI / Flask / Streamlit)
├── requirements.txt               # Dependency minimal runtime Python
└── HANDOFF.md                     # Dokumen panduan ini
```

> **Catatan berdasarkan stack web:**
> - **Backend Python (Streamlit / FastAPI / Flask):** Pakai `predict.py`, `requirements.txt`, dan `artifacts/` (`.joblib` + `teams_state.json`).
> - **Pure Frontend (Next.js / React / Vite / HTML-JS):** Cukup pakai `artifacts/model_params.json` dan `artifacts/teams_state.json`.

---

## Ringkasan Model Produksi

- **Algoritma:** Dual `PoissonRegressor` (`poisson_h` untuk gol tuan rumah, `poisson_a` untuk gol tamu) + `StandardScaler`.
- **Data Latih Produksi:** 2.235 laga EPL (musim 2019/20–2024/25; musim 2018/19 sebagai warm-up Elo & rolling 5 laga).
- **Urutan Kelas Konsisten:** `["H", "D", "A"]` (Home Win, Draw, Away Win).
- **Evaluasi Uji Musim 2024/25 (375 laga):**
  - **Mode Default (9 fitur — Tanpa Odds, `alpha=0.1`):** Accuracy `53.60%`, Log-Loss `0.9844`, Brier `0.5885`, Macro F1 `0.4019`.
  - **Mode Opsional (12 fitur — Dengan Odds, `alpha=0.1`):** Accuracy `55.20%`, Log-Loss `0.9715`, Brier `0.5790`, Macro F1 `0.4140`.

### Daftar Fitur
1. **Default — 9 fitur (`no_odds`):**
   `Home_Roll5_Pts`, `Away_Roll5_Pts`, `Home_Roll5_GF`, `Away_Roll5_GF`, `Home_Roll5_GA`, `Away_Roll5_GA`, `Home_Roll5_SOT`, `Away_Roll5_SOT`, `EloDiff`
2. **Opsional — 12 fitur (`with_odds`):**
   9 fitur di atas + `Prob_Odds_H`, `Prob_Odds_D`, `Prob_Odds_A` (implied probability dari odds desimal B365 dengan overround removal).

---

## Cara Pakai di Python (`predict.py`)

```python
from predict import predict_match

# 1. Mode Default (Tanpa Odds)
res_default = predict_match("Arsenal", "Liverpool")

# 2. Mode Opsional (Dengan Odds B365)
res_odds = predict_match(
    "Arsenal",
    "Liverpool",
    odds={"H": 2.30, "D": 3.40, "A": 3.10},
)

# 3. Dengan penyesuaian kondisi tim opsional dari UI
res_custom = predict_match(
    "Arsenal",
    "Liverpool",
    overrides={
        "home": {"roll5_pts": 2.4, "elo": 1760},
        "away": {"roll5_gf": 1.8},
    },
)
```

### Struktur Output `predict_match(...)`
- `match`: `{"home_team": "...", "away_team": "..."}`
- `mode`: `"no_odds"` atau `"with_odds"`
- `classes`: `["H", "D", "A"]`
- `probabilities`: `{"H": float, "D": float, "A": float}` (total = `1.0`)
- `predicted_outcome`: `"H" | "D" | "A"`
- `expected_goals`: `{"lambda_home": float, "lambda_away": float}`
- `top_scores`: 3 skor paling mungkin `[{"score": "1-1", "home_goals": 1, "away_goals": 1, "prob": float}, ...]`
- `over_2_5_prob`: probabilitas total gol $\ge 3$
- `btts_prob`: probabilitas kedua tim mencetak gol ($r \ge 1, c \ge 1$)
- `team_comparison`: `home` & `away` berisi `elo`, `strength_score` (skala 50–95), `roll5_pts`, `roll5_gf`, `roll5_ga`, `roll5_sot`, `last5_results` (array `"M"/"S"/"K"` terlama → terbaru)
- `used_features`: nilai fitur aktual yang masuk ke model

---

## Cara Pakai di Pure Frontend JS/TS (`model_params.json`)

Untuk menghitung $\lambda_H$ dan $\lambda_A$ langsung di browser tanpa Python:
1. Susun vektor fitur $x$ sesuai urutan `model_params[mode].features`.
2. Standarisasi: $z_i = (x_i - \text{scaler\_mean}_i) / \text{scaler\_scale}_i$.
3. Hitung:
   - $\lambda_H = \exp(\sum z_i \cdot \text{coef\_home}_i + \text{intercept\_home})$
   - $\lambda_A = \exp(\sum z_i \cdot \text{coef\_away}_i + \text{intercept\_away})$
4. Bangun matriks Poisson 11×11 ($r, c \in \{0..10\}$) dengan $P(k; \lambda) = e^{-\lambda} \lambda^k / k!$, lalu normalisasi agar total matriks = `1.0` untuk memperoleh `H` ($r>c$), `D` ($r=c$), `A` ($r<c$), `top_scores`, `over_2_5_prob`, dan `btts_prob`.

---

## Prompt Siap Pakai Jika Membuka Chat Baru di Folder Web

> "Baca file `HANDOFF.md` di folder ini. Tolong buatkan aplikasi web prediksi pertandingan EPL menggunakan artefak yang sudah tersedia di `artifacts/` (filter 20 tim aktif `active_2425: true`, fitur pilih Home vs Away, panel opsional Sesuaikan Kondisi Tim / Odds, tampilan probabilitas H/D/A, Expected Goals, Top 3 Skor, Over 2.5, BTTS, dan perbandingan 5 laga terakhir)."
