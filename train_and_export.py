"""
EPL Poisson Prediction — Production Training & Export Pipeline
==============================================================
Disinkronkan 100% dengan notebook eksperimen `682024076_1_DS.ipynb`:
  - Dataset        : EPL_2018_2027_under_1mb.csv (3.150 laga, 2018/19–2026/27)
  - Pembagian Data : Train (2018/19–2024/25, 2.660) + Val (2025/26, 380) = 3.040 laga latih final;
                     Test (2026/27, 110 laga) murni untuk evaluasi akhir.
  - Elo Rating     : initial=1500, k=20, home_advantage=50, update batch per tanggal.
  - Fitur          : Feature C (24 fitur pra-laga) + SimpleImputer(strategy="mean") + StandardScaler().
  - Model Terpilih : Poisson [Grid-Tuned] (Feat C) dengan alpha=0.25, MAX_GOALS=10.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.preprocessing import LabelEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "EPL_2018_2027_under_1mb.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

# Urutan kelas internal notebook [A, D, H] & label ekspor JSON
NB_CLASSES = ["A", "D", "H"]
EXPORT_CLASSES = ["H", "D", "A"]

TRAIN_SEASONS = [
    "2018/2019", "2019/2020", "2020/2021", "2021/2022",
    "2022/2023", "2023/2024", "2024/2025",
]
VAL_SEASON = "2025/2026"
TEST_SEASON = "2026/2027"

ELO_INIT = 1500.0
ELO_HOME_ADV = 50.0
ELO_K = 20.0

BEST_ALPHA = 0.25
MAX_GOALS = 10

FEATS_A: list[str] = []
for _stat in ["r5_pts", "r5_gf", "r5_ga", "r5_shots", "r5_sot"]:
    FEATS_A.extend([f"home_{_stat}", f"away_{_stat}", f"diff_{_stat}"])

FEATS_B: list[str] = ["elo_home", "elo_away", "elo_diff"] + FEATS_A + [
    "home_rest_days", "away_rest_days", "diff_rest_days",
]
FEATS_C: list[str] = FEATS_B + ["p_h", "p_d", "p_a"]


def short_season(season_str: str) -> str:
    """Mengubah '2026/2027' menjadi '2026/27'."""
    parts = season_str.split("/")
    if len(parts) == 2 and len(parts[1]) == 4:
        return f"{parts[0]}/{parts[1][2:]}"
    return season_str


def compute_elo(
    df: pd.DataFrame,
    k: float = ELO_K,
    home_advantage: float = ELO_HOME_ADV,
    initial_elo: float = ELO_INIT,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Menghitung rating Elo pra-laga dengan update batch per tanggal (identik Cell 27 notebook)."""
    elo_ratings: dict[str, float] = {}
    elo_home_list: list[tuple[int, float]] = []
    elo_away_list: list[tuple[int, float]] = []

    df_sorted = df.sort_values("Date", kind="stable").copy()
    for date in df_sorted["Date"].unique():
        date_matches = df_sorted[df_sorted["Date"] == date]
        batch_updates: list[tuple[str, float, str, float]] = []

        for idx, row in date_matches.iterrows():
            home = row["HomeTeam"]
            away = row["AwayTeam"]
            if home not in elo_ratings:
                elo_ratings[home] = initial_elo
            if away not in elo_ratings:
                elo_ratings[away] = initial_elo

            elo_home_list.append((int(idx), elo_ratings[home]))
            elo_away_list.append((int(idx), elo_ratings[away]))

            elo_h = elo_ratings[home] + home_advantage
            elo_a = elo_ratings[away]
            expected_h = 1.0 / (1.0 + 10.0 ** ((elo_a - elo_h) / 400.0))
            expected_a = 1.0 - expected_h

            if row["FTR"] == "H":
                actual_h, actual_a = 1.0, 0.0
            elif row["FTR"] == "A":
                actual_h, actual_a = 0.0, 1.0
            else:
                actual_h, actual_a = 0.5, 0.5

            batch_updates.append((home, k * (actual_h - expected_h), away, k * (actual_a - expected_a)))

        for home, dh, away, da in batch_updates:
            elo_ratings[home] += dh
            elo_ratings[away] += da

    elo_home_df = pd.DataFrame(elo_home_list, columns=["idx", "elo_home"]).set_index("idx")
    elo_away_df = pd.DataFrame(elo_away_list, columns=["idx", "elo_away"]).set_index("idx")
    result = pd.concat([elo_home_df, elo_away_df], axis=1)
    result["elo_diff"] = result["elo_home"] - result["elo_away"]
    return result, elo_ratings


def compute_rolling_features(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Menghitung fitur rolling 5 laga terakhir dengan shift(1) & min_periods=1 (identik Cell 28 notebook)."""
    records: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        if row["FTR"] == "H":
            pts_home, res_home, res_away = 3, "M", "K"
        elif row["FTR"] == "D":
            pts_home, res_home, res_away = 1, "S", "S"
        else:
            pts_home, res_home, res_away = 0, "K", "M"
        pts_away = 3 - pts_home if row["FTR"] != "D" else 1

        records.append({
            "match_idx": int(idx),
            "date": row["Date"],
            "team": row["HomeTeam"],
            "is_home": True,
            "pts": pts_home,
            "gf": float(row["FTHG"]) if pd.notna(row["FTHG"]) else np.nan,
            "ga": float(row["FTAG"]) if pd.notna(row["FTAG"]) else np.nan,
            "shots": float(row["HS"]) if pd.notna(row.get("HS")) else np.nan,
            "sot": float(row["HST"]) if pd.notna(row.get("HST")) else np.nan,
            "result_label": res_home,
        })
        records.append({
            "match_idx": int(idx),
            "date": row["Date"],
            "team": row["AwayTeam"],
            "is_home": False,
            "pts": pts_away,
            "gf": float(row["FTAG"]) if pd.notna(row["FTAG"]) else np.nan,
            "ga": float(row["FTHG"]) if pd.notna(row["FTHG"]) else np.nan,
            "shots": float(row["AS"]) if pd.notna(row.get("AS")) else np.nan,
            "sot": float(row["AST"]) if pd.notna(row.get("AST")) else np.nan,
            "result_label": res_away,
        })

    team_df = pd.DataFrame(records).sort_values(["team", "date", "match_idx"]).reset_index(drop=True)
    for col in ["pts", "gf", "ga", "shots", "sot"]:
        team_df[f"r5_{col}"] = (
            team_df.groupby("team")[col]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
        )

    team_df["prev_date"] = team_df.groupby("team")["date"].shift(1)
    team_df["rest_days"] = (team_df["date"] - team_df["prev_date"]).dt.days.clip(upper=30).fillna(14)
    return team_df


def prepare_full_dataframe(csv_path: Path) -> tuple[pd.DataFrame, dict[str, float], pd.DataFrame]:
    df_raw = pd.read_csv(csv_path)
    df = df_raw[df_raw["FTR"].isin(["H", "D", "A"])].copy()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df = df.sort_values("Date", kind="stable").reset_index(drop=True)

    le = LabelEncoder()
    le.classes_ = np.array(NB_CLASSES)
    df["y"] = le.transform(df["FTR"])

    elo_df, final_elo = compute_elo(df)
    df = df.join(elo_df)

    team_records = compute_rolling_features(df)
    roll_cols = ["r5_pts", "r5_gf", "r5_ga", "r5_shots", "r5_sot", "rest_days"]
    home_rec = (
        team_records[team_records["is_home"]]
        .set_index("match_idx")[roll_cols]
        .rename(columns={c: f"home_{c}" for c in roll_cols})
    )
    away_rec = (
        team_records[~team_records["is_home"]]
        .set_index("match_idx")[roll_cols]
        .rename(columns={c: f"away_{c}" for c in roll_cols})
    )
    df = df.join(home_rec).join(away_rec)
    for col in roll_cols:
        df[f"diff_{col}"] = df[f"home_{col}"] - df[f"away_{col}"]

    odds_cols = ["B365H", "B365D", "B365A"]
    has_b365 = df[odds_cols].notna().all(axis=1)
    df["p_h"] = np.nan
    df["p_d"] = np.nan
    df["p_a"] = np.nan
    if has_b365.sum() > 0:
        inv = 1.0 / df.loc[has_b365, odds_cols].values.astype(float)
        probs = inv / inv.sum(axis=1, keepdims=True)
        df.loc[has_b365, "p_h"] = probs[:, 0]
        df.loc[has_b365, "p_d"] = probs[:, 1]
        df.loc[has_b365, "p_a"] = probs[:, 2]

    return df, final_elo, team_records


def fit_notebook_poisson(
    X: pd.DataFrame,
    goals_home: np.ndarray,
    goals_away: np.ndarray,
    alpha: float = BEST_ALPHA,
) -> tuple[SimpleImputer, StandardScaler, PoissonRegressor, PoissonRegressor]:
    imputer = SimpleImputer(strategy="mean")
    scaler = StandardScaler()
    X_arr = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
    X_clean = imputer.fit_transform(X_arr)
    X_scaled = scaler.fit_transform(X_clean)

    model_home = PoissonRegressor(alpha=alpha, max_iter=2000)
    model_away = PoissonRegressor(alpha=alpha, max_iter=2000)
    model_home.fit(X_scaled, goals_home)
    model_away.fit(X_scaled, goals_away)
    return imputer, scaler, model_home, model_away


def predict_proba_adh(
    imputer: SimpleImputer,
    scaler: StandardScaler,
    model_home: PoissonRegressor,
    model_away: PoissonRegressor,
    X: pd.DataFrame,
) -> np.ndarray:
    """Mengembalikan probabilitas urutan [P(A), P(D), P(H)] identik PoissonOutcome notebook."""
    X_arr = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
    X_scaled = scaler.transform(imputer.transform(X_arr))
    lh = model_home.predict(X_scaled)
    la = model_away.predict(X_scaled)
    g = np.arange(MAX_GOALS + 1)
    I, J = np.meshgrid(g, g, indexing="ij")
    ph = poisson.pmf(g[None, :], lh[:, None])
    pa = poisson.pmf(g[None, :], la[:, None])
    joint = ph[:, :, None] * pa[:, None, :]

    n = len(lh)
    p_a = joint[:, I < J].reshape(n, -1).sum(axis=1)
    p_d = joint[:, I == J].reshape(n, -1).sum(axis=1)
    p_h = joint[:, I > J].reshape(n, -1).sum(axis=1)
    probs = np.column_stack([p_a, p_d, p_h])
    return probs / probs.sum(axis=1, keepdims=True)


def evaluate_adh(probs_adh: np.ndarray, y_true: np.ndarray, model_label: str) -> dict[str, Any]:
    pred = probs_adh.argmax(axis=1)
    n_correct = int((pred == y_true).sum())
    n_total = int(len(y_true))
    O = np.eye(3)[y_true]
    brier = float(np.mean(np.sum((probs_adh - O) ** 2, axis=1)))
    f1_per = f1_score(y_true, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "Model": model_label,
        "Benar": f"{n_correct}/{n_total}",
        "Accuracy (%)": round(float(accuracy_score(y_true, pred)) * 100.0, 2),
        "Log-Loss": round(float(log_loss(y_true, probs_adh, labels=[0, 1, 2])), 4),
        "Brier Score": round(brier, 4),
        "Macro F1": round(float(f1_score(y_true, pred, average="macro", zero_division=0)), 4),
        "F1_H": round(float(f1_per[2]), 4),
        "F1_D": round(float(f1_per[1]), 4),
        "F1_A": round(float(f1_per[0]), 4),
    }


def build_teams_state(
    df: pd.DataFrame,
    final_elo: dict[str, float],
    team_records: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    """
    Membangun snapshot kondisi tim yang 100% sinkron dengan `build_team_history(df)`
    di Cell 63 notebook `682024076_1_DS.ipynb`.
    """
    latest_season_full = TEST_SEASON
    latest_season_short = short_season(latest_season_full)
    active_teams = set(df.loc[df["Season"] == latest_season_full, "HomeTeam"].unique()) | set(
        df.loc[df["Season"] == latest_season_full, "AwayTeam"].unique()
    )

    all_elos = list(final_elo.values())
    min_elo, max_elo = min(all_elos), max(all_elos)
    elo_span = max(max_elo - min_elo, 1e-6)

    teams_state: dict[str, dict[str, Any]] = {}
    for team in sorted(final_elo.keys()):
        # Sama persis dengan Cell 63: sort_values("date") lalu iloc[-1]
        t_nb = team_records[team_records["team"] == team].sort_values("date")
        last_row = t_nb.iloc[-1]
        last5_rows = t_nb.tail(5)

        elo_val = float(final_elo[team])
        strength_score = round(50.0 + ((elo_val - min_elo) / elo_span) * 45.0, 1)
        is_active = team in active_teams

        r5_pts = float(last_row["r5_pts"])
        r5_gf = float(last_row["r5_gf"])
        r5_ga = float(last_row["r5_ga"])
        r5_shots = float(last_row["r5_shots"])
        r5_sot = float(last_row["r5_sot"])

        teams_state[team] = {
            "active_current": is_active,
            "active_season": latest_season_short,
            "active_2425": is_active,
            "elo": round(elo_val, 6),
            "strength_score": float(strength_score),
            "roll5_pts": round(r5_pts, 6),
            "roll5_gf": round(r5_gf, 6),
            "roll5_ga": round(r5_ga, 6),
            "roll5_shots": round(r5_shots, 6),
            "roll5_sot": round(r5_sot, 6),
            "last5_results": last5_rows["result_label"].tolist(),
            "last_match_date": last_row["date"].strftime("%Y-%m-%d"),
            "matches_played_total": int(len(t_nb)),
        }

    return teams_state


def build_matchup_odds(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    df_latest = (
        df[df["Season"] == TEST_SEASON]
        .dropna(subset=["B365H", "B365D", "B365A"])
        .sort_values("Date")
    )
    latest = df_latest.groupby(["HomeTeam", "AwayTeam"], as_index=False).last()
    matchup_odds: dict[str, dict[str, Any]] = {}
    for _, row in latest.iterrows():
        key = f"{row['HomeTeam']}|{row['AwayTeam']}"
        matchup_odds[key] = {
            "H": round(float(row["B365H"]), 2),
            "D": round(float(row["B365D"]), 2),
            "A": round(float(row["B365A"]), 2),
            "date": row["Date"].strftime("%Y-%m-%d"),
            "season": short_season(str(row["Season"])),
        }
    return dict(sorted(matchup_odds.items()))


def assert_no_nan(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"Nilai NaN/Inf ditemukan di {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_nan(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_no_nan(v, f"{path}[{i}]")


def main() -> None:
    print("=" * 72)
    print("SINKRONISASI MODEL WEB APP DENGAN NOTEBOOK 682024076_1_DS.ipynb")
    print("=" * 72)

    df, final_elo, team_records = prepare_full_dataframe(DATA_PATH)

    mask_train = df["Season"].isin(TRAIN_SEASONS)
    mask_val = df["Season"] == VAL_SEASON
    mask_test = df["Season"] == TEST_SEASON
    mask_trainval = mask_train | mask_val

    X_trainval = df.loc[mask_trainval, FEATS_C]
    X_test = df.loc[mask_test, FEATS_C]
    y_test = df.loc[mask_test, "y"].values

    # Latih model final: PoissonOutcome(alpha=0.25) pada Train + Validation (3.040 laga)
    imp_c, sc_c, mh_c, ma_c = fit_notebook_poisson(
        X_trainval,
        df.loc[mask_trainval, "FTHG"].values,
        df.loc[mask_trainval, "FTAG"].values,
        alpha=BEST_ALPHA,
    )
    # Juga latih varian Feature B (21 fitur murni tanpa kolom odds) sebagai referensi/cadangan
    imp_b, sc_b, mh_b, ma_b = fit_notebook_poisson(
        df.loc[mask_trainval, FEATS_B],
        df.loc[mask_trainval, "FTHG"].values,
        df.loc[mask_trainval, "FTAG"].values,
        alpha=BEST_ALPHA,
    )

    probs_test_c = predict_proba_adh(imp_c, sc_c, mh_c, ma_c, X_test)
    probs_test_b = predict_proba_adh(imp_b, sc_b, mh_b, ma_b, df.loc[mask_test, FEATS_B])
    probs_test_odds = df.loc[mask_test, ["p_a", "p_d", "p_h"]].values

    eval_rows = [
        evaluate_adh(probs_test_c, y_test, "Poisson [Grid-Tuned] (Feat C - 24 Fitur)"),
        evaluate_adh(probs_test_b, y_test, "Poisson [Grid-Tuned] (Feat B - 21 Fitur)"),
        evaluate_adh(probs_test_odds, y_test, "Baseline Odds Bet365"),
    ]
    print("\nEvaluasi pada Test 2026/27 (110 laga):")
    print(pd.DataFrame(eval_rows).to_string(index=False))

    # Bundle utama (dipakai baik tanpa odds maupun dengan odds, identik Cell 62 notebook)
    bundle_main = {
        "mode": "notebook_feat_c",
        "classes": EXPORT_CLASSES,
        "features": FEATS_C,
        "alpha": BEST_ALPHA,
        "max_goals": MAX_GOALS,
        "trained_seasons": "2018/19-2025/26",
        "n_train_matches": int(mask_trainval.sum()),
        "imputer": imp_c,
        "scaler": sc_c,
        "poisson_h": mh_c,
        "poisson_a": ma_c,
    }

    teams_state = build_teams_state(df, final_elo, team_records)
    matchup_odds = build_matchup_odds(df)
    n_active = sum(1 for v in teams_state.values() if v["active_current"])

    def extract_params(bundle: dict[str, Any], mode_label: str) -> dict[str, Any]:
        return {
            "mode": mode_label,
            "classes": EXPORT_CLASSES,
            "features": bundle["features"],
            "alpha": float(bundle["alpha"]),
            "max_goals": int(bundle["max_goals"]),
            "cv_log_loss": 0.9653,
            "val_log_loss": 1.0174,
            "test_log_loss": eval_rows[0]["Log-Loss"],
            "trained_seasons": bundle["trained_seasons"],
            "n_train_matches": bundle["n_train_matches"],
            "imputer_mean": [float(x) for x in bundle["imputer"].statistics_],
            "scaler_mean": [float(x) for x in bundle["scaler"].mean_],
            "scaler_scale": [float(x) for x in bundle["scaler"].scale_],
            "coef_home": [float(x) for x in bundle["poisson_h"].coef_],
            "intercept_home": float(bundle["poisson_h"].intercept_),
            "coef_away": [float(x) for x in bundle["poisson_a"].coef_],
            "intercept_away": float(bundle["poisson_a"].intercept_),
        }

    model_params = {
        "classes": EXPORT_CLASSES,
        "selected_model": "Poisson [Grid-Tuned] (Feat C)",
        "dataset_summary": {
            "source_file": DATA_PATH.name,
            "seasons_range": "2018/19-2026/27",
            "trained_seasons": "2018/19-2025/26",
            "eval_train_seasons": "2018/19-2024/25",
            "eval_val_seasons": "2025/26",
            "eval_test_seasons": "2026/27",
            "latest_season": "2026/27",
            "latest_season_matches": int(mask_test.sum()),
            "latest_match_date": df["Date"].max().strftime("%Y-%m-%d"),
            "total_matches_raw": int(len(df)),
            "total_matches_clean": int(len(df)),
            "n_train_matches": int(mask_trainval.sum()),
            "n_eval_test_matches": int(mask_test.sum()),
            "total_teams": int(len(teams_state)),
            "active_teams_count": int(n_active),
        },
        "elo_config": {"init": ELO_INIT, "home_advantage": ELO_HOME_ADV, "k_factor": ELO_K},
        "evaluation_test": eval_rows,
        "no_odds": extract_params(bundle_main, "no_odds"),
        "with_odds": extract_params(bundle_main, "with_odds"),
    }

    assert_no_nan(model_params, "model_params")
    assert_no_nan(teams_state, "teams_state")
    assert_no_nan(matchup_odds, "matchup_odds")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({**bundle_main, "mode": "no_odds"}, ARTIFACTS_DIR / "poisson_no_odds.joblib")
    joblib.dump({**bundle_main, "mode": "with_odds"}, ARTIFACTS_DIR / "poisson_with_odds.joblib")
    with open(ARTIFACTS_DIR / "model_params.json", "w", encoding="utf-8") as f:
        json.dump(model_params, f, indent=2, ensure_ascii=False, allow_nan=False)
    with open(ARTIFACTS_DIR / "teams_state.json", "w", encoding="utf-8") as f:
        json.dump(teams_state, f, indent=2, ensure_ascii=False, allow_nan=False)
    with open(ARTIFACTS_DIR / "matchup_odds.json", "w", encoding="utf-8") as f:
        json.dump(matchup_odds, f, indent=2, ensure_ascii=False, allow_nan=False)

    print("\n[OK] Artefak berhasil diperbarui sesuai notebook 682024076_1_DS.ipynb.")


if __name__ == "__main__":
    main()
