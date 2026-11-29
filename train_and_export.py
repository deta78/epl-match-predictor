"""
EPL Dual-Mode Poisson Prediction — Production Training & Export Pipeline
========================================================================
Membangun, mengevaluasi, melatih ulang, dan mengekspor 2 versi model
Dual PoissonRegressor untuk aplikasi web produksi:
  1. Model Default (9 fitur — Tanpa Odds)
  2. Model Opsional (12 fitur — Dengan Odds Bet365)

Artefak output disimpan ke folder `artifacts/`:
  - poisson_no_odds.joblib
  - poisson_with_odds.joblib
  - model_params.json
  - teams_state.json
"""

from __future__ import annotations

import json
import math
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

# =============================================================================
# KONFIGURASI GLOBAL
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_CANDIDATES = [
    BASE_DIR / "EPL_2018_2027_under_1mb.csv",
    BASE_DIR.parent / "EPL_2018_2027_under_1mb.csv",
    BASE_DIR.parent / "Eksperimen" / "EPL_2018_2027_under_1mb.csv",
    BASE_DIR / "epl_2018_2025_tampilan_rapi.xlsx",
    BASE_DIR.parent / "epl_2018_2025_tampilan_rapi.xlsx",
    BASE_DIR.parent / "Eksperimen" / "epl_2018_2025_tampilan_rapi.xlsx",
]
DATA_PATH = next((p for p in DATA_CANDIDATES if p.exists()), DATA_CANDIDATES[0])
ARTIFACTS_DIR = BASE_DIR / "artifacts"

# Urutan kelas konsisten di seluruh pipeline & inferensi
CLASSES = ["H", "D", "A"]

FEATURES_NO_ODDS = [
    "Home_Roll5_Pts",
    "Away_Roll5_Pts",
    "Home_Roll5_GF",
    "Away_Roll5_GF",
    "Home_Roll5_GA",
    "Away_Roll5_GA",
    "Home_Roll5_SOT",
    "Away_Roll5_SOT",
    "EloDiff",
]

FEATURES_WITH_ODDS = FEATURES_NO_ODDS + [
    "Prob_Odds_H",
    "Prob_Odds_D",
    "Prob_Odds_A",
]

CORE_COLS = [
    "Musim", "Date", "HomeTeam", "AwayTeam",
    "FTHG", "FTAG", "FTR",
    "HTHG", "HTAG", "HS", "AS", "HST", "AST",
    "B365H", "B365D", "B365A",
]

ALPHA_GRID = [0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
MAX_GOALS = 10

# Parameter Elo (sesuai notebook CRIPS_DM.ipynb)
ELO_INIT = 1500.0
ELO_HOME_ADV = 100.0
ELO_K = 20.0


# =============================================================================
# 1. LOADER DATASET (MENDUKUNG OPENPYXL & FALLBACK STDLIB XML)
# =============================================================================
def _col_letters_to_idx(col_str: str) -> int:
    idx = 0
    for ch in col_str:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def load_excel_safe(path: Path, sheet_index: int = 0) -> pd.DataFrame:
    """Membaca file .xlsx dengan pandas/openpyxl atau fallback zipfile XML."""
    try:
        return pd.read_excel(path, sheet_name=sheet_index)
    except ImportError:
        ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        with zipfile.ZipFile(path, "r") as z:
            shared: list[str] = []
            if "xl/sharedStrings.xml" in z.namelist():
                root = ET.fromstring(z.read("xl/sharedStrings.xml"))
                for si in root.findall("main:si", ns):
                    shared.append(
                        "".join(
                            t.text or ""
                            for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")
                        )
                    )

            wb = ET.fromstring(z.read("xl/workbook.xml"))
            rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
            rel_map = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
            sheet_el = wb.findall(".//main:sheet", ns)[sheet_index]
            rid = sheet_el.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
            target = rel_map[rid]
            if not target.startswith("xl/"):
                target = "xl/" + target.lstrip("/")

            root = ET.fromstring(z.read(target))
            rows_data: list[dict[int, Any]] = []
            max_col = 0
            for row in root.findall(".//main:sheetData/main:row", ns):
                r_dict: dict[int, Any] = {}
                for c in row.findall("main:c", ns):
                    ref = c.attrib.get("r", "")
                    m = re.match(r"([A-Z]+)", ref)
                    ci = _col_letters_to_idx(m.group(1)) if m else len(r_dict)
                    if ci + 1 > max_col:
                        max_col = ci + 1
                    cell_type = c.attrib.get("t")
                    v = c.find("main:v", ns)
                    if cell_type == "s" and v is not None:
                        val = shared[int(v.text)]
                    elif cell_type == "inlineStr":
                        is_el = c.find("main:is", ns)
                        val = (
                            "".join(
                                x.text or ""
                                for x in is_el.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")
                            )
                            if is_el is not None
                            else None
                        )
                    elif v is not None:
                        val = v.text
                    else:
                        val = None
                    r_dict[ci] = val
                rows_data.append(r_dict)

        header = [rows_data[0].get(i, f"Unnamed_{i}") for i in range(max_col)]
        records = [[r.get(i, None) for i in range(max_col)] for r in rows_data[1:]]
        return pd.DataFrame(records, columns=header)


def load_dataset(path: Path) -> pd.DataFrame:
    """Membaca dataset pertandingan dari file .csv atau .xlsx."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan di: {path}")
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, low_memory=False)
    return load_excel_safe(path)


def _parse_season_code(val: Any) -> int:
    """Konversi format musim ('2026/2027', '26/27', atau 2627) menjadi kode integer 4 digit (2627)."""
    s = str(val).strip()
    if "/" in s or "-" in s:
        parts = re.split(r"[/-]", s)
        if len(parts) >= 2:
            y1 = int(parts[0].strip()) % 100
            y2 = int(parts[1].strip()) % 100
            return y1 * 100 + y2
    return int(float(s))


def season_code_to_str(code: int) -> str:
    """Format kode musim integer (mis. 2627) menjadi string '2026/27'."""
    return f"20{code // 100:02d}/{code % 100:02d}"


# =============================================================================
# 2. DATA PREPARATION & FEATURE ENGINEERING
# =============================================================================
def prepare_dataset(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float], pd.DataFrame]:
    """
    Membersihkan data, menghitung Elo kronologis, rolling 5 laga anti-leakage,
    dan probabilitas implied odds B365 (overround removal).

    Returns:
        df_full    : Seluruh laga valid dengan fitur (termasuk awal musim)
        df_model   : Data bersih tanpa NaN rolling 5 laga & odds
        elo_dict   : State Elo akhir semua tim sampai pertandingan terakhir dataset
        team_logs  : Log pertandingan per tim terurut kronologis
    """
    df_in = df_raw.copy()
    if "Musim" not in df_in.columns and "Season" in df_in.columns:
        df_in["Musim"] = df_in["Season"].map(_parse_season_code)
    else:
        df_in["Musim"] = df_in["Musim"].map(_parse_season_code)

    df = df_in[CORE_COLS].dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]).copy()
    df = df.drop_duplicates(subset=["Date", "HomeTeam", "AwayTeam"]).copy()

    # Konversi tipe numerik dengan aman
    num_cols = ["Musim", "FTHG", "FTAG", "HTHG", "HTAG", "HS", "AS", "HST", "AST", "B365H", "B365D", "B365A"]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Musim", "FTHG", "FTAG", "HS", "AS", "HST", "AST"]).copy()
    df["Musim"] = df["Musim"].astype(int)
    df["HomeTeam"] = df["HomeTeam"].astype(str).str.strip()
    df["AwayTeam"] = df["AwayTeam"].astype(str).str.strip()
    df["FTR"] = df["FTR"].astype(str).str.strip()
    df["Date_dt"] = pd.to_datetime(df["Date"], dayfirst=True)
    df = df.sort_values(["Date_dt", "HomeTeam", "AwayTeam"]).reset_index(drop=True)

    # Perbaikan anomali logika tembakan (Shots on Target <= Total Shots)
    df["HST"] = np.minimum(df["HST"], df["HS"])
    df["AST"] = np.minimum(df["AST"], df["AS"])

    # 1) Implied Probability Odds Bet365 (Overround Removal)
    inv_h = 1.0 / df["B365H"]
    inv_d = 1.0 / df["B365D"]
    inv_a = 1.0 / df["B365A"]
    overround = inv_h + inv_d + inv_a
    df["Prob_Odds_H"] = inv_h / overround
    df["Prob_Odds_D"] = inv_d / overround
    df["Prob_Odds_A"] = inv_a / overround

    # 2) Elo Rating Kronologis (Pra-Pertandingan -> Update Pasca-Pertandingan)
    elo_dict: dict[str, float] = {}
    home_elos: list[float] = []
    away_elos: list[float] = []

    for _, row in df.iterrows():
        h, a = row["HomeTeam"], row["AwayTeam"]
        elo_h = elo_dict.get(h, ELO_INIT)
        elo_a = elo_dict.get(a, ELO_INIT)
        home_elos.append(elo_h)
        away_elos.append(elo_a)

        exp_h = 1.0 / (1.0 + 10.0 ** ((elo_a - (elo_h + ELO_HOME_ADV)) / 400.0))
        s_h = 1.0 if row["FTR"] == "H" else (0.5 if row["FTR"] == "D" else 0.0)
        elo_dict[h] = elo_h + ELO_K * (s_h - exp_h)
        elo_dict[a] = elo_a + ELO_K * ((1.0 - s_h) - (1.0 - exp_h))

    df["HomeElo"] = home_elos
    df["AwayElo"] = away_elos
    df["EloDiff"] = df["HomeElo"] - df["AwayElo"]

    # 3) Performa 5 Laga Terakhir (Anti-Leakage via shift(1))
    df["MatchIdx"] = df.index
    home_logs = pd.DataFrame({
        "MatchIdx": df["MatchIdx"],
        "Musim": df["Musim"],
        "Date_dt": df["Date_dt"],
        "Team": df["HomeTeam"],
        "GF": df["FTHG"].astype(float),
        "GA": df["FTAG"].astype(float),
        "SOT": df["HST"].astype(float),
        "Pts": df["FTR"].map({"H": 3.0, "D": 1.0, "A": 0.0}),
        "ResultLabel": df["FTR"].map({"H": "M", "D": "S", "A": "K"}),
    })
    away_logs = pd.DataFrame({
        "MatchIdx": df["MatchIdx"],
        "Musim": df["Musim"],
        "Date_dt": df["Date_dt"],
        "Team": df["AwayTeam"],
        "GF": df["FTAG"].astype(float),
        "GA": df["FTHG"].astype(float),
        "SOT": df["AST"].astype(float),
        "Pts": df["FTR"].map({"A": 3.0, "D": 1.0, "H": 0.0}),
        "ResultLabel": df["FTR"].map({"A": "M", "D": "S", "H": "K"}),
    })
    team_logs = (
        pd.concat([home_logs, away_logs], ignore_index=True)
        .sort_values(["Team", "Date_dt", "MatchIdx"])
        .reset_index(drop=True)
    )

    for col in ["Pts", "GF", "GA", "SOT"]:
        team_logs[f"Roll5_{col}"] = team_logs.groupby("Team")[col].transform(
            lambda s: s.shift(1).rolling(5).mean()
        )

    roll_cols = ["MatchIdx", "Team", "Roll5_Pts", "Roll5_GF", "Roll5_GA", "Roll5_SOT"]
    df = df.merge(
        team_logs[roll_cols].rename(columns={c: f"Home_{c}" for c in roll_cols[2:]}),
        left_on=["MatchIdx", "HomeTeam"],
        right_on=["MatchIdx", "Team"],
        how="left",
    ).drop(columns=["Team"])
    df = df.merge(
        team_logs[roll_cols].rename(columns={c: f"Away_{c}" for c in roll_cols[2:]}),
        left_on=["MatchIdx", "AwayTeam"],
        right_on=["MatchIdx", "Team"],
        how="left",
    ).drop(columns=["MatchIdx", "Team"])

    df_model = df.dropna(
        subset=["Home_Roll5_Pts", "Away_Roll5_Pts", "Prob_Odds_H", "Prob_Odds_D", "Prob_Odds_A"]
    ).reset_index(drop=True)
    return df, df_model, elo_dict, team_logs


# =============================================================================
# 3. UTILITAS MODEL POISSON & EVALUASI (URUTAN KELAS KONSISTEN: H, D, A)
# =============================================================================
def poisson_to_1x2_probs(lam_h: np.ndarray, lam_a: np.ndarray, max_goals: int = MAX_GOALS) -> np.ndarray:
    """Konversi ekspektasi gol (lambda_H, lambda_A) ke probabilitas kelas [H, D, A]."""
    goals = np.arange(max_goals + 1)
    probs = np.zeros((len(lam_h), 3), dtype=float)
    for i, (lh, la) in enumerate(zip(lam_h, lam_a)):
        p_h = poisson.pmf(goals, max(float(lh), 1e-6))
        p_a = poisson.pmf(goals, max(float(la), 1e-6))
        mat = np.outer(p_h, p_a)  # mat[r, c] = P(Home=r, Away=c)
        p_home = float(np.tril(mat, k=-1).sum())  # r > c
        p_draw = float(np.trace(mat))             # r == c
        p_away = float(np.triu(mat, k=1).sum())   # r < c
        total = p_home + p_draw + p_away
        probs[i] = [p_home / total, p_draw / total, p_away / total]
    return probs


def fit_dual_poisson(
    X: pd.DataFrame,
    y_hg: pd.Series,
    y_ag: pd.Series,
    alpha: float,
) -> tuple[StandardScaler, PoissonRegressor, PoissonRegressor]:
    """Melatih satu StandardScaler bersama + dua PoissonRegressor (Home & Away)."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X.values)

    reg_h = PoissonRegressor(alpha=alpha, max_iter=1000)
    reg_a = PoissonRegressor(alpha=alpha, max_iter=1000)
    reg_h.fit(X_scaled, y_hg.values)
    reg_a.fit(X_scaled, y_ag.values)
    return scaler, reg_h, reg_a


def predict_dual_poisson_probs(
    scaler: StandardScaler,
    reg_h: PoissonRegressor,
    reg_a: PoissonRegressor,
    X: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Memprediksi lambda_H, lambda_A, dan probabilitas [H, D, A]."""
    X_scaled = scaler.transform(X.values)
    lam_h = reg_h.predict(X_scaled)
    lam_a = reg_a.predict(X_scaled)
    probs = poisson_to_1x2_probs(lam_h, lam_a, max_goals=MAX_GOALS)
    return lam_h, lam_a, probs


def log_loss_hda(y_true: pd.Series | np.ndarray, probs_hda: np.ndarray) -> float:
    """
    Menghitung 3-class log_loss secara akurat untuk probabilitas berurutan [H, D, A].
    sklearn.metrics.log_loss mensyaratkan urutan label leksikografis ['A', 'D', 'H'],
    sehingga kolom probabilitas dipetakan [H, D, A] -> [A, D, H] tepat saat memanggil sklearn.
    """
    probs_adh = probs_hda[:, [2, 1, 0]]
    return float(log_loss(y_true, probs_adh, labels=["A", "D", "H"]))


def tune_poisson_alpha(
    train_df: pd.DataFrame,
    features: list[str],
    alpha_grid: list[float] = ALPHA_GRID,
    n_splits: int = 5,
) -> tuple[float, float]:
    """Mencari alpha optimal dengan TimeSeriesSplit berdasarkan 3-class Log-Loss."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    X_tr = train_df[features]
    y_tr = train_df["FTR"]
    y_hg = train_df["FTHG"]
    y_ag = train_df["FTAG"]

    best_alpha = alpha_grid[0]
    best_cv_ll = float("inf")

    for alpha in alpha_grid:
        fold_losses = []
        for tr_idx, val_idx in tscv.split(X_tr):
            scaler, reg_h, reg_a = fit_dual_poisson(
                X_tr.iloc[tr_idx], y_hg.iloc[tr_idx], y_ag.iloc[tr_idx], alpha=alpha
            )
            _, _, val_probs = predict_dual_poisson_probs(scaler, reg_h, reg_a, X_tr.iloc[val_idx])
            fold_losses.append(log_loss_hda(y_tr.iloc[val_idx], val_probs))
        mean_ll = float(np.mean(fold_losses))
        if mean_ll < best_cv_ll:
            best_cv_ll = mean_ll
            best_alpha = alpha

    return best_alpha, best_cv_ll


def evaluate_predictions(name: str, y_true: pd.Series, probs: np.ndarray) -> dict[str, Any]:
    """Evaluasi lengkap dengan urutan kelas konsisten [H, D, A]."""
    y_arr = y_true.values
    y_onehot = np.column_stack([(y_arr == c).astype(int) for c in CLASSES])
    preds = np.array(CLASSES)[np.argmax(probs, axis=1)]

    acc = accuracy_score(y_arr, preds)
    mf1 = f1_score(y_arr, preds, average="macro", zero_division=0)
    f1_per_class = f1_score(y_arr, preds, labels=CLASSES, average=None, zero_division=0)  # [H, D, A]
    ll = log_loss_hda(y_arr, probs)
    brier = float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))
    correct = int((preds == y_arr).sum())

    return {
        "Model": name,
        "Benar": f"{correct}/{len(y_arr)}",
        "Accuracy (%)": round(acc * 100.0, 2),
        "Log-Loss": round(ll, 4),
        "Brier Score": round(brier, 4),
        "Macro F1": round(float(mf1), 4),
        "F1_H": round(float(f1_per_class[0]), 4),
        "F1_D": round(float(f1_per_class[1]), 4),
        "F1_A": round(float(f1_per_class[2]), 4),
    }


# =============================================================================
# 4. SNAPSHOT KONDISI TIM TERBARU (SAMPAI PERTANDINGAN TERAKHIR DATASET)
# =============================================================================
def build_teams_state(
    df_full: pd.DataFrame,
    elo_dict: dict[str, float],
    team_logs: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    """
    Menghitung snapshot kondisi terakhir setiap tim sampai pertandingan
    terakhir di dataset (termasuk strength_score skala ~50–95).
    """
    latest_season = int(df_full["Musim"].max())
    latest_season_str = season_code_to_str(latest_season)
    active_teams_latest = set(df_full.loc[df_full["Musim"] == latest_season, "HomeTeam"].unique()) | set(
        df_full.loc[df_full["Musim"] == latest_season, "AwayTeam"].unique()
    )

    all_elos = list(elo_dict.values())
    min_elo, max_elo = min(all_elos), max(all_elos)
    elo_span = max(max_elo - min_elo, 1e-6)

    teams_state: dict[str, dict[str, Any]] = {}
    for team in sorted(elo_dict.keys()):
        t_log = team_logs[team_logs["Team"] == team].sort_values(["Date_dt", "MatchIdx"])
        last5 = t_log.tail(5)

        elo_val = float(elo_dict[team])
        # Normalisasi proporsional Elo ke rentang 50.0 - 95.0 (dalam skala 0-100)
        strength_score = round(50.0 + ((elo_val - min_elo) / elo_span) * 45.0, 1)
        is_active = team in active_teams_latest

        teams_state[team] = {
            "active_current": is_active,
            "active_season": latest_season_str,
            "active_2425": is_active,
            "elo": round(elo_val, 2),
            "strength_score": float(strength_score),
            "roll5_pts": round(float(last5["Pts"].mean()), 4),
            "roll5_gf": round(float(last5["GF"].mean()), 4),
            "roll5_ga": round(float(last5["GA"].mean()), 4),
            "roll5_sot": round(float(last5["SOT"].mean()), 4),
            "last5_results": last5["ResultLabel"].tolist(),  # terlama -> terbaru
            "last_match_date": last5["Date_dt"].iloc[-1].strftime("%Y-%m-%d"),
            "matches_played_total": int(len(t_log)),
        }

    return teams_state


def build_matchup_odds(df_full: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """
    Mengekstrak odds Bet365 (B365H, B365D, B365A) khusus dari musim terbaru
    di dataset agar fokus peluang pasar tidak tercampur odds musim lama.
    """
    latest_season = int(df_full["Musim"].max())
    df_valid = (
        df_full[df_full["Musim"] == latest_season]
        .dropna(subset=["B365H", "B365D", "B365A"])
        .sort_values("Date_dt")
    )
    latest = df_valid.groupby(["HomeTeam", "AwayTeam"], as_index=False).last()

    matchup_odds: dict[str, dict[str, Any]] = {}
    for _, row in latest.iterrows():
        m_int = int(row["Musim"])
        season_str = f"20{m_int // 100:02d}/{m_int % 100:02d}"
        key = f"{row['HomeTeam']}|{row['AwayTeam']}"
        matchup_odds[key] = {
            "H": round(float(row["B365H"]), 2),
            "D": round(float(row["B365D"]), 2),
            "A": round(float(row["B365A"]), 2),
            "date": row["Date_dt"].strftime("%Y-%m-%d"),
            "season": season_str,
        }
    return dict(sorted(matchup_odds.items()))


# =============================================================================
# 5. VALIDASI ANTI-NaN & PARITAS JOBLIB VS JSON
# =============================================================================
def assert_no_nan(obj: Any, path: str = "root") -> None:
    """Memastikan tidak ada NaN atau Inf di dalam struktur JSON."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"Nilai NaN/Inf ditemukan di {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_nan(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_no_nan(v, f"{path}[{i}]")


def verify_json_parity(bundle: dict[str, Any], params: dict[str, Any], sample_X: np.ndarray) -> float:
    """Memastikan prediksi manual dari model_params.json identik dengan .joblib."""
    scaler = bundle["scaler"]
    reg_h = bundle["poisson_h"]
    reg_a = bundle["poisson_a"]

    X_s = scaler.transform(sample_X)
    lam_h_joblib = reg_h.predict(X_s)
    lam_a_joblib = reg_a.predict(X_s)

    mean = np.array(params["scaler_mean"], dtype=float)
    scale = np.array(params["scaler_scale"], dtype=float)
    z = (sample_X - mean) / scale
    lam_h_json = np.exp(z @ np.array(params["coef_home"]) + float(params["intercept_home"]))
    lam_a_json = np.exp(z @ np.array(params["coef_away"]) + float(params["intercept_away"]))

    max_diff = float(max(np.max(np.abs(lam_h_joblib - lam_h_json)), np.max(np.abs(lam_a_joblib - lam_a_json))))
    if max_diff > 1e-9:
        raise AssertionError(f"Selisih prediksi joblib vs JSON terlalu besar: {max_diff}")
    return max_diff


# =============================================================================
# 6. MAIN PIPELINE
# =============================================================================
def main() -> None:
    print("=" * 72)
    print("EPL DUAL-MODE POISSON — TRAINING, EVALUASI & EKSPOR PRODUKSI")
    print("=" * 72)
    print(f"Sumber dataset          : {DATA_PATH}")

    # 1. Load & Prepare Data
    df_raw = load_dataset(DATA_PATH)
    df_full, df_model, elo_dict, team_logs = prepare_dataset(df_raw)

    all_seasons = sorted(int(s) for s in df_full["Musim"].unique())
    warmup_season = all_seasons[0]
    model_seasons = [s for s in all_seasons if s > warmup_season]
    first_train_season = model_seasons[0]
    latest_season = model_seasons[-1]
    latest_season_raw_count = int((df_full["Musim"] == latest_season).sum())

    # Jika musim terakhir masih berjalan (<300 laga), gabungkan musim penuh sebelumnya + musim berjalan sebagai data uji
    if latest_season_raw_count < 300 and len(model_seasons) >= 3:
        eval_test_start = model_seasons[-2]
    else:
        eval_test_start = latest_season
    eval_train_end = max(s for s in model_seasons if s < eval_test_start)

    eval_train_df = df_model[
        (df_model["Musim"] >= first_train_season) & (df_model["Musim"] <= eval_train_end)
    ].reset_index(drop=True)
    eval_test_df = df_model[df_model["Musim"] >= eval_test_start].reset_index(drop=True)
    prod_train_df = df_model[
        (df_model["Musim"] >= first_train_season) & (df_model["Musim"] <= latest_season)
    ].reset_index(drop=True)

    warmup_label = season_code_to_str(warmup_season)
    eval_train_label = f"{season_code_to_str(first_train_season)}-{season_code_to_str(eval_train_end)}"
    eval_test_label = (
        season_code_to_str(latest_season)
        if eval_test_start == latest_season
        else f"{season_code_to_str(eval_test_start)}-{season_code_to_str(latest_season)}"
    )
    prod_train_label = f"{season_code_to_str(first_train_season)}-{season_code_to_str(latest_season)}"
    seasons_range_label = f"{season_code_to_str(warmup_season)}-{season_code_to_str(latest_season)}"
    latest_date_str = df_full["Date_dt"].max().strftime("%Y-%m-%d")

    print(f"Total laga mentah       : {len(df_full)} ({seasons_range_label}, s/d {latest_date_str})")
    print(f"Dataset bersih (roll 5) : {len(df_model)}")
    print(f"Warm-up ({warmup_label})       : {(df_model['Musim'] == warmup_season).sum()} laga")
    print(f"Eval Train ({eval_train_label}): {len(eval_train_df)} laga")
    print(f"Eval Test  ({eval_test_label}): {len(eval_test_df)} laga")
    print(f"Prod Train ({prod_train_label}): {len(prod_train_df)} laga")
    print(f"Urutan kelas konsisten  : {CLASSES}")

    # 2. Tuning TimeSeriesSplit(5) untuk kedua versi model
    print("\n--- 1. HYPERPARAMETER TUNING (TimeSeriesSplit n_splits=5) ---")
    best_alpha_no_odds, cv_ll_no_odds = tune_poisson_alpha(eval_train_df, FEATURES_NO_ODDS)
    best_alpha_with_odds, cv_ll_with_odds = tune_poisson_alpha(eval_train_df, FEATURES_WITH_ODDS)

    print(f"Model Default (9 fitur  - Tanpa Odds) : alpha={best_alpha_no_odds} | CV Log-Loss={cv_ll_no_odds:.4f}")
    print(f"Model Opsional (12 fitur - Dengan Odds): alpha={best_alpha_with_odds} | CV Log-Loss={cv_ll_with_odds:.4f}")

    # 3. Evaluasi Perbandingan pada Data Uji
    print(f"\n--- 2. EVALUASI PERBANDINGAN PADA DATA UJI ({eval_test_label}) ---")
    sc_no_eval, rh_no_eval, ra_no_eval = fit_dual_poisson(
        eval_train_df[FEATURES_NO_ODDS], eval_train_df["FTHG"], eval_train_df["FTAG"], alpha=best_alpha_no_odds
    )
    _, _, probs_no_odds_test = predict_dual_poisson_probs(
        sc_no_eval, rh_no_eval, ra_no_eval, eval_test_df[FEATURES_NO_ODDS]
    )

    sc_wo_eval, rh_wo_eval, ra_wo_eval = fit_dual_poisson(
        eval_train_df[FEATURES_WITH_ODDS], eval_train_df["FTHG"], eval_train_df["FTAG"], alpha=best_alpha_with_odds
    )
    _, _, probs_with_odds_test = predict_dual_poisson_probs(
        sc_wo_eval, rh_wo_eval, ra_wo_eval, eval_test_df[FEATURES_WITH_ODDS]
    )

    probs_odds_baseline = eval_test_df[["Prob_Odds_H", "Prob_Odds_D", "Prob_Odds_A"]].values

    eval_rows = [
        evaluate_predictions("Poisson Default (9 fitur - Tanpa Odds)", eval_test_df["FTR"], probs_no_odds_test),
        evaluate_predictions("Poisson Opsional (12 fitur - Dengan Odds)", eval_test_df["FTR"], probs_with_odds_test),
        evaluate_predictions("Baseline Odds Bet365", eval_test_df["FTR"], probs_odds_baseline),
    ]
    eval_df = pd.DataFrame(eval_rows).sort_values("Log-Loss").reset_index(drop=True)
    print(eval_df.to_string(index=False))

    # 4. Latih Ulang Model Produksi dengan Data Lengkap
    print(f"\n--- 3. PELATIHAN ULANG MODEL PRODUKSI ({prod_train_label}) ---")
    sc_no_prod, rh_no_prod, ra_no_prod = fit_dual_poisson(
        prod_train_df[FEATURES_NO_ODDS], prod_train_df["FTHG"], prod_train_df["FTAG"], alpha=best_alpha_no_odds
    )
    sc_wo_prod, rh_wo_prod, ra_wo_prod = fit_dual_poisson(
        prod_train_df[FEATURES_WITH_ODDS], prod_train_df["FTHG"], prod_train_df["FTAG"], alpha=best_alpha_with_odds
    )

    bundle_no_odds = {
        "mode": "no_odds",
        "classes": CLASSES,
        "features": FEATURES_NO_ODDS,
        "alpha": best_alpha_no_odds,
        "max_goals": MAX_GOALS,
        "trained_seasons": prod_train_label,
        "n_train_matches": int(len(prod_train_df)),
        "scaler": sc_no_prod,
        "poisson_h": rh_no_prod,
        "poisson_a": ra_no_prod,
    }
    bundle_with_odds = {
        "mode": "with_odds",
        "classes": CLASSES,
        "features": FEATURES_WITH_ODDS,
        "alpha": best_alpha_with_odds,
        "max_goals": MAX_GOALS,
        "trained_seasons": prod_train_label,
        "n_train_matches": int(len(prod_train_df)),
        "scaler": sc_wo_prod,
        "poisson_h": rh_wo_prod,
        "poisson_a": ra_wo_prod,
    }

    # 5. Bangun Snapshot Kondisi Tim Terbaru & Riwayat Odds Pasangan Tim
    teams_state = build_teams_state(df_full, elo_dict, team_logs)
    matchup_odds = build_matchup_odds(df_full)
    n_active = sum(1 for v in teams_state.values() if v["active_current"])

    def extract_json_params(bundle: dict[str, Any], cv_ll: float) -> dict[str, Any]:
        return {
            "mode": bundle["mode"],
            "classes": bundle["classes"],
            "features": bundle["features"],
            "alpha": float(bundle["alpha"]),
            "max_goals": int(bundle["max_goals"]),
            "cv_log_loss": round(float(cv_ll), 4),
            "trained_seasons": bundle["trained_seasons"],
            "n_train_matches": bundle["n_train_matches"],
            "scaler_mean": [float(x) for x in bundle["scaler"].mean_],
            "scaler_scale": [float(x) for x in bundle["scaler"].scale_],
            "coef_home": [float(x) for x in bundle["poisson_h"].coef_],
            "intercept_home": float(bundle["poisson_h"].intercept_),
            "coef_away": [float(x) for x in bundle["poisson_a"].coef_],
            "intercept_away": float(bundle["poisson_a"].intercept_),
        }

    model_params = {
        "classes": CLASSES,
        "dataset_summary": {
            "source_file": DATA_PATH.name,
            "seasons_range": seasons_range_label,
            "trained_seasons": prod_train_label,
            "eval_train_seasons": eval_train_label,
            "eval_test_seasons": eval_test_label,
            "latest_season": season_code_to_str(latest_season),
            "latest_season_matches": latest_season_raw_count,
            "latest_match_date": latest_date_str,
            "total_matches_raw": int(len(df_full)),
            "total_matches_clean": int(len(df_model)),
            "n_train_matches": int(len(prod_train_df)),
            "n_eval_test_matches": int(len(eval_test_df)),
            "total_teams": int(len(teams_state)),
            "active_teams_count": int(n_active),
        },
        "elo_config": {"init": ELO_INIT, "home_advantage": ELO_HOME_ADV, "k_factor": ELO_K},
        "evaluation_test": eval_rows,
        "no_odds": extract_json_params(bundle_no_odds, cv_ll_no_odds),
        "with_odds": extract_json_params(bundle_with_odds, cv_ll_with_odds),
    }

    # 6. Validasi Anti-NaN & Paritas Joblib vs JSON
    assert_no_nan(model_params, "model_params")
    assert_no_nan(teams_state, "teams_state")
    assert_no_nan(matchup_odds, "matchup_odds")
    diff_no = verify_json_parity(bundle_no_odds, model_params["no_odds"], eval_test_df[FEATURES_NO_ODDS].values[:20])
    diff_wo = verify_json_parity(bundle_with_odds, model_params["with_odds"], eval_test_df[FEATURES_WITH_ODDS].values[:20])

    # 7. Ekspor Semua Artefak ke artifacts/
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    path_joblib_no = ARTIFACTS_DIR / "poisson_no_odds.joblib"
    path_joblib_wo = ARTIFACTS_DIR / "poisson_with_odds.joblib"
    path_model_json = ARTIFACTS_DIR / "model_params.json"
    path_teams_json = ARTIFACTS_DIR / "teams_state.json"
    path_odds_json = ARTIFACTS_DIR / "matchup_odds.json"

    joblib.dump(bundle_no_odds, path_joblib_no)
    joblib.dump(bundle_with_odds, path_joblib_wo)
    with open(path_model_json, "w", encoding="utf-8") as f:
        json.dump(model_params, f, indent=2, ensure_ascii=False, allow_nan=False)
    with open(path_teams_json, "w", encoding="utf-8") as f:
        json.dump(teams_state, f, indent=2, ensure_ascii=False, allow_nan=False)
    with open(path_odds_json, "w", encoding="utf-8") as f:
        json.dump(matchup_odds, f, indent=2, ensure_ascii=False, allow_nan=False)

    print(f"Model produksi dilatih pada {len(prod_train_df)} laga (musim {prod_train_label}).")
    print(f"Paritas joblib vs JSON  : max_diff_no_odds={diff_no:.2e}, max_diff_with_odds={diff_wo:.2e}")
    print(
        f"Snapshot tim diekspor   : {len(teams_state)} total tim "
        f"({n_active} tim aktif musim {season_code_to_str(latest_season)})"
    )
    print(
        f"Odds musim {season_code_to_str(latest_season)}      : {len(matchup_odds)} pasangan kandang-tandang"
    )
    print("\nArtefak tersimpan di:", ARTIFACTS_DIR)
    for p in [path_joblib_no, path_joblib_wo, path_model_json, path_teams_json, path_odds_json]:
        print(f"  - {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
