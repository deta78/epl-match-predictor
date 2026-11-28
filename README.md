# Prediksi Pertandingan Liga Inggris (EPL Match Predictor)

Aplikasi web interaktif berbasis **Streamlit** untuk memprediksi hasil pertandingan Premier League menggunakan model **Dual Poisson** (`poisson_no_odds.joblib` dan `poisson_with_odds.joblib`).

## Fitur Utama

- **Pemilihan Pertandingan (20 Tim Aktif 2024/25):** Pilih tim tuan rumah & tamu lengkap dengan tombol tukar cepat (`⇄`), plus opsi menampilkan 9 tim historis/degradasi.
- **Mode Dual Model:**
  - **Default (9 Fitur — Tanpa Odds):** Otomatis menggunakan data performa 5 laga terakhir & Elo terbaru dari `artifacts/teams_state.json`.
  - **Opsional (12 Fitur — Dengan Odds B365):** Aktifkan di panel *Sesuaikan Kondisi Tim / Odds (Opsional)* untuk menggabungkan sinyal pasar (dengan *overround removal*).
- **Simulasi Kondisi Tim:** Sesuaikan manual Elo rating, poin 5 laga, rata-rata cetak gol, kebobolan, dan *shots on target*.
- **Hasil Prediksi Lengkap:**
  - Probabilitas 1X2 (`H / D / A`) dalam *stacked progress bar*
  - Perkiraan Skor Paling Mungkin (Top 3 skor Poisson)
  - Expected Goals (`xG`), Over 2.5 Goals, dan BTTS (*Both Teams To Score*)
  - Narasi alasan prediksi dinamis & perbandingan kondisi kedua tim (termasuk 5 laga terakhir `M/S/K`)

## Cara Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi akan terbuka secara lokal di `http://localhost:8501`.
