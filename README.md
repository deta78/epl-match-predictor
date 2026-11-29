# Prediksi Pertandingan Liga Inggris (EPL Match Predictor)

Aplikasi web interaktif berbasis **Streamlit** untuk memprediksi hasil pertandingan Premier League menggunakan model **Dual Poisson** (`poisson_no_odds.joblib` dan `poisson_with_odds.joblib`).

---

## Struktur Proyek

```text
Web_App/
├── .streamlit/
│   └── config.toml                   # Konfigurasi tema gelap (Dark Mode) Streamlit
├── artifacts/
│   ├── poisson_no_odds.joblib        # Model Default (9 fitur — Tanpa Odds)
│   ├── poisson_with_odds.joblib      # Model Opsional (12 fitur — Dengan Odds B365)
│   ├── model_params.json             # Parameter koefisien, scaler, & ringkasan evaluasi model
│   ├── teams_state.json              # Snapshot kondisi akhir 32 tim (20 tim aktif 2026/27)
│   └── matchup_odds.json             # Data odds B365 khusus musim 2026/27 (110 laga berjalan)
├── assets/
│   └── logos/                        # 32 logo tim Premier League (.png)
├── EPL_2018_2027_under_1mb.csv       # Dataset EPL 2018/19 s/d pekan ke-11 musim 2026/27 (3.150 laga)
├── app.py                            # Aplikasi utama Streamlit (UI & visualisasi prediksi)
├── predict.py                        # Modul inferensi Dual Poisson
├── train_and_export.py               # Pipeline feature engineering, training, evaluasi, & ekspor model
└── requirements.txt                  # Daftar dependency Python
```

---

## Fitur Utama Aplikasi Web

- **Pemilihan Pertandingan (20 Klub Aktif Musim 2026/27):** Pilih tim tuan rumah & tamu lengkap dengan logo klub, warna ciri khas klub otomatis (dengan deteksi anti-bentrok warna), tombol tukar cepat (`⇄`), serta opsi menampilkan 12 klub historis/degradasi disertai penanda tanggal data terakhirnya.
- **Mode Dual Model:**
  - **Default (9 Fitur — Statistik Murni):** Otomatis menggunakan *snapshot* performa 5 laga terakhir & Elo terbaru musim 2026/27 berjalan (`23 Nov 2026`) dari `artifacts/teams_state.json`.
  - **Opsional (12 Fitur — + Peluang Pasar Bet365):** Aktifkan di panel *Pengaturan Tambahan & Simulasi (Opsional)* untuk menggunakan data peluang pasar Bet365 khusus musim `2026/27` dari `artifacts/matchup_odds.json` (otomatis memakai estimasi berbasis kekuatan Elo terbaru `2026/27` apabila kedua tim belum bertemu musim ini, serta tetap menyediakan opsi simulasi manual).
- **Simulasi Kondisi Tim (*What-If Analysis*):** Sesuaikan manual rating kekuatan Elo, poin 5 laga, rata-rata cetak gol, kebobolan, dan tembakan tepat sasaran.
- **Hasil Prediksi Lengkap:**
  - Probabilitas 1X2 (`H / D / A`) dalam *stacked progress bar* sesuai warna ciri khas masing-masing tim
  - Perkiraan Skor Paling Mungkin (Top 3 skor dari matriks probabilitas Poisson)
  - Expected Goals (`xG`), Over 2.5 Goals, dan BTTS (*Both Teams To Score*)
  - Narasi alasan prediksi dinamis & perbandingan kondisi kedua tim (termasuk 5 laga terakhir `M/S/K`)

---

## Ringkasan Teknis & Evaluasi Model

- **Algoritma:** Dual `PoissonRegressor` (`poisson_h` untuk ekspektasi gol tuan rumah $\lambda_H$, `poisson_a` untuk ekspektasi gol tamu $\lambda_A$) + `StandardScaler`.
- **Dataset Sumber:** `EPL_2018_2027_under_1mb.csv` — **3.150 pertandingan** (musim 2018/19 s/d pekan ke-11 musim 2026/27, `10 Agu 2018 – 23 Nov 2026`).
- **Data Latih Produksi:** **2.711 pertandingan** bersih (musim 2019/20–2026/27; musim 2018/19 digunakan sebagai *warm-up* Elo Rating & *rolling* 5 laga).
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

### Hasil Evaluasi pada Data Uji Musim 2025/26–2026/27 (476 Pertandingan)

| Model | Prediksi Benar | Accuracy (%) | Log-Loss | Brier Score | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Poisson Opsional (12 Fitur — Dengan Odds, `alpha=0.1`)** | 227 / 476 | 47.69% | 1.0145 | 0.6083 | 0.3584 |
| **Baseline Implied Odds Bet365** | 234 / 476 | 49.16% | 1.0156 | 0.6093 | 0.3676 |
| **Poisson Default (9 Fitur — Tanpa Odds, `alpha=0.1`)** | 233 / 476 | 48.95% | 1.0231 | 0.6145 | 0.3706 |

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

Artefak di dalam `artifacts/` sudah siap pakai sehingga tidak perlu dilatih ulang untuk menjalankan web. Jika ingin memperbarui dataset CSV (`EPL_2018_2027_under_1mb.csv`) dan mengekspor ulang seluruh artefak:

```bash
python train_and_export.py
```

---

## Keterbatasan Sistem & Pengembangan Selanjutnya

Sebagai bagian dari transparansi evaluasi model Data Science, aplikasi ini memiliki beberapa batasan yang perlu diperhatikan:

1. **Cakupan Data Statis (*Snapshot* Musim 2026/27 per 23 Nov 2026):**
   - Statistik performa tim di `artifacts/teams_state.json` merupakan *snapshot* hingga pekan ke-11 musim 2026/27 (**23 Nov 2026**), dan belum terhubung ke pembaruan otomatis (*live API*) secara *real-time*.
   - Untuk 12 klub historis/degradasi (seperti *Burnley*, *West Ham*, *Wolves*, *Leicester*, *Southampton*, hingga *Cardiff*), statistik bawaannya berasal dari pertandingan terakhir klub tersebut di Premier League. Aplikasi secara otomatis menampilkan catatan peringatan ketika pengguna memilih klub historis, dan menyediakan fitur **Simulasi Kondisi Tim** untuk menyesuaikan statistik secara manual.
   - Pembaruan ke pekan atau musim berikutnya dapat dilakukan tanpa mengubah kode web: cukup memperbarui dataset pertandingan dan menjalankan ulang `python train_and_export.py`.

2. **Karakteristik Prediksi Hasil Seri (`F1_D = 0.0` pada Keputusan *Argmax*):**
   - Pengambilan keputusan kelas tunggal berbasis probabilitas tertinggi ($\arg\max(P_H, P_D, P_A)$) menghasilkan nilai `F1_D = 0.0` — fenomena yang juga terjadi pada *Baseline Implied Odds Bet365*.
   - Secara matematis, pada distribusi Poisson independen, probabilitas seri umumnya berada di rentang `20%–28%` sehingga jarang menjadi nilai tertinggi dibanding peluang menang salah satu tim. Meski demikian, besaran peluang seri tetap terkalibrasi secara proporsional sebagaimana tercermin dari nilai *Log-Loss* (`1.0145`) dan *Brier Score* (`0.6083`).

3. **Faktor Kontekstual Non-Statistik:**
   - Model 9 fitur murni mengandalkan tren performa historis dan Elo Rating, sehingga belum menangkap faktor mendadak menjelang laga seperti cedera pemain kunci, akumulasi kartu, pergantian pelatih, atau rotasi jadwal kompetisi Eropa (sebagian informasi ini baru tercermin ketika mode **Peluang Pasar / 12 Fitur** diaktifkan).

4. **Rencana Pengembangan ke Depan:**
   - Integrasi pipeline *data ingestion* otomatis (misalnya menarik CSV musim terbaru dari *football-data.co.uk* atau API jadwal pertandingan) agar `teams_state.json` dan `matchup_odds.json` terperbarui setiap pekan.
   - Eksplorasi model **Dixon-Coles** (koreksi korelasi skor rendah `0-0` dan `1-1`) serta *probability threshold tuning* untuk meningkatkan sensitivitas klasifikasi hasil Seri (`D`).
