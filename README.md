# Prediksi Pertandingan Liga Inggris (EPL Match Predictor)

Aplikasi web interaktif berbasis **Streamlit** untuk memprediksi hasil pertandingan Premier League menggunakan model **Dual Poisson** (`poisson_no_odds.joblib` dan `poisson_with_odds.joblib`).

---

## Struktur Proyek

```text
Web_App/
├── .streamlit/
│   └── config.toml                # Konfigurasi tema gelap (Dark Mode) Streamlit
├── artifacts/
│   ├── poisson_no_odds.joblib     # Model Default (9 fitur — Tanpa Odds)
│   ├── poisson_with_odds.joblib   # Model Opsional (12 fitur — Dengan Odds B365)
│   ├── model_params.json          # Parameter koefisien, scaler, & hasil evaluasi model
│   └── teams_state.json           # Snapshot kondisi akhir 29 tim (20 tim aktif 2024/25)
├── assets/
│   └── logos/                     # 29 logo resmi tim Premier League (.png)
├── app.py                         # Aplikasi utama Streamlit (UI & visualisasi prediksi)
├── predict.py                     # Modul inferensi Dual Poisson
├── train_and_export.py            # Pipeline feature engineering, training, evaluasi, & ekspor model
└── requirements.txt               # Daftar dependency Python
```

---

## Fitur Utama Aplikasi Web

- **Pemilihan Pertandingan (20 Tim Aktif 2024/25):** Pilih tim tuan rumah & tamu lengkap dengan logo resmi klub, warna ciri khas klub otomatis (dengan deteksi anti-bentrok warna), tombol tukar cepat (`⇄`), serta opsi menampilkan 9 tim historis/degradasi.
- **Mode Dual Model:**
  - **Default (9 Fitur — Tanpa Odds):** Otomatis menggunakan data performa 5 laga terakhir & Elo terbaru dari `artifacts/teams_state.json`.
  - **Opsional (12 Fitur — Dengan Odds B365):** Aktifkan di panel *Sesuaikan Kondisi Tim / Odds (Opsional)* untuk menggabungkan sinyal pasar (dengan *overround removal*).
- **Simulasi Kondisi Tim:** Sesuaikan manual Elo rating, poin 5 laga, rata-rata cetak gol, kebobolan, dan *shots on target*.
- **Hasil Prediksi Lengkap:**
  - Probabilitas 1X2 (`H / D / A`) dalam *stacked progress bar* sesuai warna ciri khas masing-masing tim
  - Perkiraan Skor Paling Mungkin (Top 3 skor dari matriks probabilitas Poisson)
  - Expected Goals (`xG`), Over 2.5 Goals, dan BTTS (*Both Teams To Score*)
  - Narasi alasan prediksi dinamis & perbandingan kondisi kedua tim (termasuk 5 laga terakhir `M/S/K`)

---

## Ringkasan Teknis & Evaluasi Model

- **Algoritma:** Dual `PoissonRegressor` (`poisson_h` untuk ekspektasi gol tuan rumah $\lambda_H$, `poisson_a` untuk ekspektasi gol tamu $\lambda_A$) + `StandardScaler`.
- **Data Latih Produksi:** 2.235 pertandingan EPL (musim 2019/20–2024/25; musim 2018/19 digunakan sebagai *warm-up* Elo Rating & *rolling* 5 laga).
- **Konfigurasi Elo Rating:** `Init = 1500.0`, `Home Advantage = +100.0`, `K-Factor = 20.0`.
- **Urutan Kelas Konsisten:** `["H", "D", "A"]` (*Home Win*, *Draw*, *Away Win*).

### Daftar Fitur Model
1. **Model Default — 9 Fitur (`no_odds`):**
   - `Home_Roll5_Pts`, `Away_Roll5_Pts` (Rata-rata poin 5 laga terakhir)
   - `Home_Roll5_GF`, `Away_Roll5_GF` (Rata-rata cetak gol 5 laga terakhir)
   - `Home_Roll5_GA`, `Away_Roll5_GA` (Rata-rata kebobolan 5 laga terakhir)
   - `Home_Roll5_SOT`, `Away_Roll5_SOT` (Rata-rata *Shots on Target* 5 laga terakhir)
   - `EloDiff` (`HomeElo - AwayElo` pra-pertandingan)
2. **Model Opsional — 12 Fitur (`with_odds`):**
   - 9 fitur di atas + `Prob_Odds_H`, `Prob_Odds_D`, `Prob_Odds_A` (*implied probability* dari odds desimal Bet365 dengan *overround removal*).

### Hasil Evaluasi pada Musim Uji 2024/25 (375 Pertandingan)

| Model | Prediksi Benar | Accuracy (%) | Log-Loss | Brier Score | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Poisson Default (9 Fitur — Tanpa Odds, `alpha=0.1`)** | 201 / 375 | 53.60% | 0.9844 | 0.5885 | 0.4019 |
| **Poisson Opsional (12 Fitur — Dengan Odds, `alpha=0.1`)** | 207 / 375 | 55.20% | 0.9715 | 0.5790 | 0.4140 |
| **Baseline Implied Odds Bet365** | 203 / 375 | 54.13% | 0.9711 | 0.5787 | 0.4050 |

---

## Cara Menjalankan Aplikasi Web

```bash
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi akan terbuka secara lokal di `http://localhost:8501`.

---

## Penggunaan Modul Inferensi (`predict.py`)

```python
from predict import predict_match

# 1. Mode Default (9 fitur — Tanpa Odds)
res_default = predict_match("Arsenal", "Liverpool")

# 2. Mode Opsional (12 fitur — Dengan Odds B365)
res_odds = predict_match(
    "Arsenal",
    "Liverpool",
    odds={"H": 2.30, "D": 3.40, "A": 3.10},
)

# 3. Simulasi kustom kondisi tim (override parameter)
res_custom = predict_match(
    "Arsenal",
    "Liverpool",
    overrides={
        "home": {"roll5_pts": 2.4, "elo": 1760},
        "away": {"roll5_gf": 1.8},
    },
)
```

### Melatih Ulang Model (`train_and_export.py`)

Artefak di dalam `artifacts/` sudah siap pakai sehingga tidak perlu dilatih ulang untuk menjalankan web. Jika ingin menjalankan ulang pipeline training dari dataset Excel (`epl_2018_2025_tampilan_rapi.xlsx`):

```bash
python train_and_export.py
```
