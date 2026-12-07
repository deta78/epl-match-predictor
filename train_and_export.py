"""
EPL Binary Poisson Prediction — Production Training, Analytics & Export Pipeline
================================================================================
Disinkronkan 100% dengan notebook `EPL_Prediksi_H_vs_A_tanpa_seri.ipynb`:
  - Dataset        : EPL_2018_2027_under_1mb.csv (3.150 laga awal, 2018/19–2026/27)
  - Fitur Historis : Elo Rating (init=1500, k=20, home_adv=50) & Rolling 5 laga (shift(1))
                     dihitung pada SELURUH 3.150 laga (termasuk seri) agar riwayat tim utuh.
  - Draw Removal   : Laga seri (FTR == 'D') dibersihkan untuk pemodelan -> 2.420 laga (A=0, H=1):
                     Train (2018/19–2024/25, 2.064) + Val (2025/26, 276) = 2.340 laga latih final;
                     Test (2026/27, 80 laga non-seri) murni untuk evaluasi akhir.
  - Model Terpilih : PoissonOutcomeBinary [Grid-Tuned] (alpha=0.25, MAX_GOALS=10)
                     untuk Feature C (24 fitur dengan odds) dan Feature B (21 fitur tanpa odds).
  - Analytics Base : Mengekspor `artifacts/analytics_summary.json` berisi hasil K-Means Clustering
                     tim 5 musim penuh terakhir (2021/22–2025/26), tren gol/skor per musim,
                     dan peringkat performa tim untuk Knowledge Base di dashboard web.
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
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    davies_bouldin_score,
    f1_score,
    log_loss,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "EPL_2018_2027_under_1mb.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

# Urutan kelas biner: A = 0, H = 1; ekspor label ["H", "A"]
EXPORT_CLASSES = ["H", "A"]

TRAIN_SEASONS = [
    "2018/2019", "2019/2020", "2020/2021", "2021/2022",
    "2022/2023", "2023/2024", "2024/2025",
]
VAL_SEASON = "2025/2026"
TEST_SEASON = "2026/2027"
LAST_5_FULL_SEASONS = [
    "2021/2022", "2022/2023", "2023/2024", "2024/2025", "2025/2026",
]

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
    """Menghitung rating Elo pra-laga pada seluruh laga (termasuk seri), update batch per tanggal."""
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
    """Menghitung fitur rolling 5 laga terakhir dengan shift(1) & min_periods=1 pada seluruh laga."""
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
            "season": row["Season"],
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
            "season": row["Season"],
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
    for c in ["p_h", "p_d", "p_a", "pb_h", "pb_a"]:
        df[c] = np.nan
    if has_b365.sum() > 0:
        inv = 1.0 / df.loc[has_b365, odds_cols].values.astype(float)
        probs = inv / inv.sum(axis=1, keepdims=True)
        df.loc[has_b365, "p_h"] = probs[:, 0]
        df.loc[has_b365, "p_d"] = probs[:, 1]
        df.loc[has_b365, "p_a"] = probs[:, 2]
        df.loc[has_b365, "pb_h"] = probs[:, 0] / (probs[:, 0] + probs[:, 2])
        df.loc[has_b365, "pb_a"] = probs[:, 2] / (probs[:, 0] + probs[:, 2])

    return df, final_elo, team_records


def fit_binary_poisson(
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


def predict_proba_binary_ah(
    imputer: SimpleImputer,
    scaler: StandardScaler,
    model_home: PoissonRegressor,
    model_away: PoissonRegressor,
    X: pd.DataFrame,
) -> np.ndarray:
    """Mengembalikan probabilitas biner [P(A), P(H)] bersyarat tidak seri (identik PoissonOutcomeBinary)."""
    X_arr = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
    X_scaled = scaler.transform(imputer.transform(X_arr))
    lh = model_home.predict(X_scaled)
    la = model_away.predict(X_scaled)
    g = np.arange(MAX_GOALS + 1)
    I, J = np.meshgrid(g, g, indexing="ij")
    ph = poisson.pmf(g[None, :], lh[:, None])
    pa = poisson.pmf(g[None, :], la[:, None])
    joint = ph[:, :, None] * pa[:, None, :]

    p_h = (joint * (I > J)[None]).sum(axis=(1, 2))
    p_a = (joint * (I < J)[None]).sum(axis=(1, 2))
    total = p_h + p_a
    return np.column_stack([p_a / total, p_h / total])


def evaluate_binary_ah(probs_ah: np.ndarray, y_true: np.ndarray, model_label: str) -> dict[str, Any]:
    pred = (probs_ah[:, 1] >= 0.5).astype(int)
    n_correct = int((pred == y_true).sum())
    n_total = int(len(y_true))
    f1_per = f1_score(y_true, pred, labels=[0, 1], average=None, zero_division=0)
    rec_per = recall_score(y_true, pred, labels=[0, 1], average=None, zero_division=0)
    return {
        "Model": model_label,
        "Benar": f"{n_correct}/{n_total}",
        "Accuracy (%)": round(float(accuracy_score(y_true, pred)) * 100.0, 2),
        "Log-Loss": round(float(log_loss(y_true, probs_ah, labels=[0, 1])), 4),
        "Brier Score": round(float(brier_score_loss(y_true, probs_ah[:, 1])), 4),
        "ROC AUC": round(float(roc_auc_score(y_true, probs_ah[:, 1])), 4),
        "Macro F1": round(float(f1_score(y_true, pred, average="macro", zero_division=0)), 4),
        "Macro Recall": round(float(recall_score(y_true, pred, average="macro", zero_division=0)), 4),
        "Recall_H": round(float(rec_per[1]), 4),
        "Recall_A": round(float(rec_per[0]), 4),
        "F1_H": round(float(f1_per[1]), 4),
        "F1_A": round(float(f1_per[0]), 4),
    }


def build_teams_state(
    df_all: pd.DataFrame,
    final_elo: dict[str, float],
    team_records: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    """
    Membangun snapshot kondisi tim yang sinkron dengan `build_team_history(df_all)`
    di Cell 67 notebook `EPL_Prediksi_H_vs_A_tanpa_seri.ipynb` (menggunakan 5 laga terakhir aktual).
    """
    latest_season_full = TEST_SEASON
    latest_season_short = short_season(latest_season_full)
    active_teams = set(df_all.loc[df_all["Season"] == latest_season_full, "HomeTeam"].unique()) | set(
        df_all.loc[df_all["Season"] == latest_season_full, "AwayTeam"].unique()
    )

    all_elos = list(final_elo.values())
    min_elo, max_elo = min(all_elos), max(all_elos)
    elo_span = max(max_elo - min_elo, 1e-6)

    teams_state: dict[str, dict[str, Any]] = {}
    for team in sorted(final_elo.keys()):
        t_nb = team_records[team_records["team"] == team].sort_values(["date", "match_idx"], kind="stable")
        last_row = t_nb.iloc[-1]
        last5_rows = t_nb.tail(5)

        elo_val = float(final_elo[team])
        strength_score = round(50.0 + ((elo_val - min_elo) / elo_span) * 45.0, 1)
        is_active = team in active_teams

        # Identik dengan build_team_history() di Cell 67 notebook H vs A
        r5_pts = float(last5_rows["pts"].mean())
        r5_gf = float(last5_rows["gf"].mean())
        r5_ga = float(last5_rows["ga"].mean())
        r5_shots = float(last5_rows["shots"].mean())
        r5_sot = float(last5_rows["sot"].mean())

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


def build_matchup_odds(df_all: pd.DataFrame) -> dict[str, dict[str, Any]]:
    df_latest = (
        df_all[df_all["Season"] == TEST_SEASON]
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


def build_analytics_summary(
    df_all: pd.DataFrame,
    team_records: pd.DataFrame,
    final_elo: dict[str, float],
    eval_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Menyusun Knowledge Base Data Analytics & Business Insight untuk bagian awal dashboard:
      1. KPI 5 musim penuh terakhir (2021/22–2025/26, 1.900 laga)
      2. K-Means Clustering (k=3) profil klub 5 musim terakhir
      3. Tren rata-rata gol & proporsi menang kandang vs tandang per musim (seluruh 9 musim)
      4. Peringkat performa klub 5 musim terakhir (poin, produktivitas gol, pertahanan, Elo)
    """
    df_5y = df_all[df_all["Season"].isin(LAST_5_FULL_SEASONS)].copy()
    rec_5y = team_records[team_records["season"].isin(LAST_5_FULL_SEASONS)].copy()

    # 1. Tren per musim (seluruh musim, ditandai mana yang masuk 5 musim penuh terakhir)
    season_trends: list[dict[str, Any]] = []
    for s in sorted(df_all["Season"].unique()):
        sub = df_all[df_all["Season"] == s]
        n_all = int(len(sub))
        n_h = int((sub["FTR"] == "H").sum())
        n_d = int((sub["FTR"] == "D").sum())
        n_a = int((sub["FTR"] == "A").sum())
        n_nd = n_h + n_a
        avg_hg = float(sub["FTHG"].mean())
        avg_ag = float(sub["FTAG"].mean())
        season_trends.append({
            "season": short_season(s),
            "season_full": s,
            "is_last_5_full": s in LAST_5_FULL_SEASONS,
            "matches": n_all,
            "non_draw_matches": n_nd,
            "home_wins": n_h,
            "draws": n_d,
            "away_wins": n_a,
            "pct_h_all": round(n_h / n_all * 100.0, 1),
            "pct_d_all": round(n_d / n_all * 100.0, 1),
            "pct_a_all": round(n_a / n_all * 100.0, 1),
            "pct_h_binary": round(n_h / max(n_nd, 1) * 100.0, 1),
            "pct_a_binary": round(n_a / max(n_nd, 1) * 100.0, 1),
            "avg_home_goals": round(avg_hg, 2),
            "avg_away_goals": round(avg_ag, 2),
            "avg_total_goals": round(avg_hg + avg_ag, 2),
        })

    # 2. Profil & K-Means Clustering Tim 5 Musim Penuh Terakhir (2021/22–2025/26)
    team_agg = (
        rec_5y.groupby("team")
        .agg(
            matches=("match_idx", "count"),
            seasons_played=("season", "nunique"),
            pts_per_game=("pts", "mean"),
            gf_per_game=("gf", "mean"),
            ga_per_game=("ga", "mean"),
            shots_per_game=("shots", "mean"),
            sot_per_game=("sot", "mean"),
            win_rate=("result_label", lambda s: (s == "M").mean() * 100.0),
            loss_rate=("result_label", lambda s: (s == "K").mean() * 100.0),
        )
        .reset_index()
    )
    team_agg["gd_per_game"] = team_agg["gf_per_game"] - team_agg["ga_per_game"]
    team_agg["elo_latest"] = team_agg["team"].map(lambda t: round(float(final_elo.get(t, ELO_INIT)), 1))

    cluster_feats = ["pts_per_game", "gf_per_game", "ga_per_game", "sot_per_game", "win_rate"]
    X_cl = StandardScaler().fit_transform(team_agg[cluster_feats].to_numpy(dtype=float))
    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    raw_labels = km.fit_predict(X_cl)
    sil_score = float(silhouette_score(X_cl, raw_labels))
    db_score = float(davies_bouldin_score(X_cl, raw_labels))

    # Urutkan klaster berdasarkan rata-rata pts_per_game tertinggi -> Tier 1, Tier 2, Tier 3
    team_agg["_raw_c"] = raw_labels
    order = (
        team_agg.groupby("_raw_c")["pts_per_game"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    tier_meta = {
        order[0]: ("Tier 1 · Elit & Penantang Juara", "#10B981", 1),
        order[1]: ("Tier 2 · Papan Tengah Kompetitif", "#38BDF8", 2),
        order[2]: ("Tier 3 · Papan Bawah & Promosi", "#F59E0B", 3),
    }

    team_clusters: list[dict[str, Any]] = []
    for _, row in team_agg.sort_values("pts_per_game", ascending=False).iterrows():
        c_label, c_color, c_rank = tier_meta[int(row["_raw_c"])]
        team_clusters.append({
            "team": str(row["team"]),
            "cluster_rank": int(c_rank),
            "cluster_label": c_label,
            "cluster_color": c_color,
            "matches": int(row["matches"]),
            "seasons_played": int(row["seasons_played"]),
            "pts_per_game": round(float(row["pts_per_game"]), 2),
            "gf_per_game": round(float(row["gf_per_game"]), 2),
            "ga_per_game": round(float(row["ga_per_game"]), 2),
            "gd_per_game": round(float(row["gd_per_game"]), 2),
            "sot_per_game": round(float(row["sot_per_game"]), 2),
            "win_rate": round(float(row["win_rate"]), 1),
            "elo_latest": float(row["elo_latest"]),
        })

    cluster_profiles: list[dict[str, Any]] = []
    for c_rank in [1, 2, 3]:
        members = [t for t in team_clusters if t["cluster_rank"] == c_rank]
        cluster_profiles.append({
            "cluster_rank": c_rank,
            "cluster_label": members[0]["cluster_label"],
            "cluster_color": members[0]["cluster_color"],
            "n_teams": len(members),
            "avg_pts": round(float(np.mean([m["pts_per_game"] for m in members])), 2),
            "avg_gf": round(float(np.mean([m["gf_per_game"] for m in members])), 2),
            "avg_ga": round(float(np.mean([m["ga_per_game"] for m in members])), 2),
            "avg_win_rate": round(float(np.mean([m["win_rate"] for m in members])), 1),
            "sample_teams": [m["team"] for m in members[:5]],
        })

    # 3. KPI 5 Musim Penuh Terakhir
    n5_all = int(len(df_5y))
    n5_h = int((df_5y["FTR"] == "H").sum())
    n5_d = int((df_5y["FTR"] == "D").sum())
    n5_a = int((df_5y["FTR"] == "A").sum())
    n5_nd = n5_h + n5_a

    # Top skor tersering dalam 5 musim terakhir
    score_series = df_5y["FTHG"].astype(int).astype(str) + "-" + df_5y["FTAG"].astype(int).astype(str)
    top_common_scores = [
        {"score": str(sc), "count": int(cnt), "pct": round(cnt / n5_all * 100.0, 1)}
        for sc, cnt in score_series.value_counts().head(6).items()
    ]

    best_model_test = eval_rows[0]
    return {
        "window_label": "5 Musim Penuh Terakhir (2021/22–2025/26)",
        "kpi_5y": {
            "total_matches": n5_all,
            "non_draw_matches": n5_nd,
            "draw_matches": n5_d,
            "draw_pct": round(n5_d / n5_all * 100.0, 1),
            "home_win_pct_binary": round(n5_h / n5_nd * 100.0, 1),
            "away_win_pct_binary": round(n5_a / n5_nd * 100.0, 1),
            "avg_total_goals": round(float((df_5y["FTHG"] + df_5y["FTAG"]).mean()), 2),
            "avg_home_goals": round(float(df_5y["FTHG"].mean()), 2),
            "avg_away_goals": round(float(df_5y["FTAG"].mean()), 2),
            "over_2_5_pct": round(float(((df_5y["FTHG"] + df_5y["FTAG"]) >= 3).mean() * 100.0), 1),
            "btts_pct": round(float(((df_5y["FTHG"] >= 1) & (df_5y["FTAG"] >= 1)).mean() * 100.0), 1),
            "n_teams_5y": int(len(team_clusters)),
        },
        "clustering": {
            "algorithm": "K-Means (k=3, StandardScaler)",
            "features_used": cluster_feats,
            "silhouette_score": round(sil_score, 4),
            "davies_bouldin_score": round(db_score, 4),
            "profiles": cluster_profiles,
            "teams": team_clusters,
        },
        "season_trends": season_trends,
        "top_common_scores_5y": top_common_scores,
        "model_upgrade_comparison": {
            "v3_class": {"label": "Versi 3 Kelas (H/D/A)", "accuracy": 46.36, "macro_f1": 0.3429, "log_loss": 1.0344},
            "v2_binary": {
                "label": "Versi 2 Kelas (H vs A)",
                "accuracy": best_model_test["Accuracy (%)"],
                "macro_f1": best_model_test["Macro F1"],
                "macro_recall": best_model_test["Macro Recall"],
                "log_loss": best_model_test["Log-Loss"],
                "roc_auc": best_model_test["ROC AUC"],
            },
        },
    }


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
    print("=" * 74)
    print("SINKRONISASI WEB APP DENGAN NOTEBOOK EPL_Prediksi_H_vs_A_tanpa_seri.ipynb")
    print("=" * 74)

    df_all, final_elo, team_records = prepare_full_dataframe(DATA_PATH)

    # Pembersihan laga seri untuk pemodelan biner (H vs A)
    df_bin = df_all[df_all["FTR"] != "D"].copy().reset_index(drop=True)
    df_bin["y"] = (df_bin["FTR"] == "H").astype(int)  # A = 0, H = 1

    mask_train = df_bin["Season"].isin(TRAIN_SEASONS)
    mask_val = df_bin["Season"] == VAL_SEASON
    mask_test = df_bin["Season"] == TEST_SEASON
    mask_trainval = mask_train | mask_val

    print(
        f"Data awal: {len(df_all)} laga | Seri dibuang: {len(df_all) - len(df_bin)} | "
        f"Non-seri: {len(df_bin)} (Train={mask_train.sum()}, Val={mask_val.sum()}, Test={mask_test.sum()})"
    )

    # Latih 2 varian model biner pada Train + Validation (2.340 laga non-seri):
    # 1) Feature C (24 fitur dengan odds Bet365)
    imp_c, sc_c, mh_c, ma_c = fit_binary_poisson(
        df_bin.loc[mask_trainval, FEATS_C],
        df_bin.loc[mask_trainval, "FTHG"].values,
        df_bin.loc[mask_trainval, "FTAG"].values,
        alpha=BEST_ALPHA,
    )
    # 2) Feature B (21 fitur murni tanpa odds)
    imp_b, sc_b, mh_b, ma_b = fit_binary_poisson(
        df_bin.loc[mask_trainval, FEATS_B],
        df_bin.loc[mask_trainval, "FTHG"].values,
        df_bin.loc[mask_trainval, "FTAG"].values,
        alpha=BEST_ALPHA,
    )

    y_test = df_bin.loc[mask_test, "y"].values
    probs_test_c = predict_proba_binary_ah(imp_c, sc_c, mh_c, ma_c, df_bin.loc[mask_test, FEATS_C])
    probs_test_b = predict_proba_binary_ah(imp_b, sc_b, mh_b, ma_b, df_bin.loc[mask_test, FEATS_B])
    probs_test_odds = df_bin.loc[mask_test, ["pb_a", "pb_h"]].values

    eval_rows = [
        evaluate_binary_ah(probs_test_c, y_test, "Poisson Binary [Grid-Tuned] (Feat C - 24 Fitur)"),
        evaluate_binary_ah(probs_test_b, y_test, "Poisson Binary [Grid-Tuned] (Feat B - 21 Fitur)"),
        evaluate_binary_ah(probs_test_odds, y_test, "Baseline Odds Bet365 (2 Kelas)"),
    ]
    print("\nEvaluasi Final pada Test 2026/27 (80 laga non-seri):")
    print(pd.DataFrame(eval_rows).to_string(index=False))

    bundle_with_odds = {
        "mode": "with_odds",
        "binary_no_draw": True,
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
    bundle_no_odds = {
        "mode": "no_odds",
        "binary_no_draw": True,
        "classes": EXPORT_CLASSES,
        "features": FEATS_B,
        "alpha": BEST_ALPHA,
        "max_goals": MAX_GOALS,
        "trained_seasons": "2018/19-2025/26",
        "n_train_matches": int(mask_trainval.sum()),
        "imputer": imp_b,
        "scaler": sc_b,
        "poisson_h": mh_b,
        "poisson_a": ma_b,
    }

    teams_state = build_teams_state(df_all, final_elo, team_records)
    matchup_odds = build_matchup_odds(df_all)
    analytics_summary = build_analytics_summary(df_all, team_records, final_elo, eval_rows)
    n_active = sum(1 for v in teams_state.values() if v["active_current"])

    def extract_params(bundle: dict[str, Any], mode_label: str) -> dict[str, Any]:
        return {
            "mode": mode_label,
            "binary_no_draw": True,
            "classes": EXPORT_CLASSES,
            "features": bundle["features"],
            "alpha": float(bundle["alpha"]),
            "max_goals": int(bundle["max_goals"]),
            "cv_log_loss": 0.5639,
            "val_log_loss": 0.5924,
            "test_log_loss": eval_rows[0]["Log-Loss"] if mode_label == "with_odds" else eval_rows[1]["Log-Loss"],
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
        "binary_no_draw": True,
        "classes": EXPORT_CLASSES,
        "selected_model": "Poisson Binary [Grid-Tuned] (Feat C)",
        "dataset_summary": {
            "source_file": DATA_PATH.name,
            "seasons_range": "2018/19-2026/27",
            "trained_seasons": "2018/19-2025/26",
            "eval_train_seasons": "2018/19-2024/25",
            "eval_val_seasons": "2025/26",
            "eval_test_seasons": "2026/27",
            "latest_season": "2026/27",
            "latest_season_matches": int((df_all["Season"] == TEST_SEASON).sum()),
            "latest_season_non_draw_matches": int(mask_test.sum()),
            "latest_match_date": df_all["Date"].max().strftime("%Y-%m-%d"),
            "total_matches_raw": int(len(df_all)),
            "draws_removed": int(len(df_all) - len(df_bin)),
            "total_matches_clean": int(len(df_bin)),
            "n_train_matches": int(mask_trainval.sum()),
            "n_eval_test_matches": int(mask_test.sum()),
            "total_teams": int(len(teams_state)),
            "active_teams_count": int(n_active),
        },
        "elo_config": {"init": ELO_INIT, "home_advantage": ELO_HOME_ADV, "k_factor": ELO_K},
        "evaluation_test": eval_rows,
        "no_odds": extract_params(bundle_no_odds, "no_odds"),
        "with_odds": extract_params(bundle_with_odds, "with_odds"),
    }

    assert_no_nan(model_params, "model_params")
    assert_no_nan(teams_state, "teams_state")
    assert_no_nan(matchup_odds, "matchup_odds")
    assert_no_nan(analytics_summary, "analytics_summary")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle_no_odds, ARTIFACTS_DIR / "poisson_no_odds.joblib")
    joblib.dump(bundle_with_odds, ARTIFACTS_DIR / "poisson_with_odds.joblib")
    with open(ARTIFACTS_DIR / "model_params.json", "w", encoding="utf-8") as f:
        json.dump(model_params, f, indent=2, ensure_ascii=False, allow_nan=False)
    with open(ARTIFACTS_DIR / "teams_state.json", "w", encoding="utf-8") as f:
        json.dump(teams_state, f, indent=2, ensure_ascii=False, allow_nan=False)
    with open(ARTIFACTS_DIR / "matchup_odds.json", "w", encoding="utf-8") as f:
        json.dump(matchup_odds, f, indent=2, ensure_ascii=False, allow_nan=False)
    with open(ARTIFACTS_DIR / "analytics_summary.json", "w", encoding="utf-8") as f:
        json.dump(analytics_summary, f, indent=2, ensure_ascii=False, allow_nan=False)

    print(
        f"\n[OK] Artefak biner (H vs A) & analytics_summary.json berhasil diekspor!\n"
        f"     Clustering 5 musim: Silhouette={analytics_summary['clustering']['silhouette_score']}, "
        f"DBI={analytics_summary['clustering']['davies_bouldin_score']}"
    )


if __name__ == "__main__":
    main()
