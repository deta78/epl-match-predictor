"""
EPL Dual-Mode Poisson — Modul Inferensi untuk Aplikasi Web
==========================================================
Memuat artefak hasil ekspor (`artifacts/*.joblib` & `artifacts/teams_state.json`)
dan menyediakan fungsi `predict_match(home_team, away_team, odds=None, overrides=None)`
dengan output lengkap untuk kebutuhan UI web.
"""

from __future__ import annotations

import json
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.stats import poisson

try:
    from sklearn.exceptions import InconsistentVersionWarning
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
except ImportError:
    pass

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_ARTIFACTS_DIR = BASE_DIR / "artifacts"
CLASSES = ["H", "D", "A"]


@lru_cache(maxsize=4)
def _load_artifacts(artifacts_dir: str, mtime_key: float = 0.0) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Memuat model .joblib dan snapshot tim dengan caching di memori."""
    art_path = Path(artifacts_dir)
    bundle_no_odds = joblib.load(art_path / "poisson_no_odds.joblib")
    bundle_with_odds = joblib.load(art_path / "poisson_with_odds.joblib")
    with open(art_path / "teams_state.json", "r", encoding="utf-8") as f:
        teams_state = json.load(f)
    return bundle_no_odds, bundle_with_odds, teams_state


def _parse_and_normalize_odds(odds: dict[str, float] | list[float] | tuple[float, float, float]) -> tuple[float, float, float]:
    """
    Konversi odds desimal (H, D, A) menjadi implied probabilities dengan overround removal.
    Mendukung dict {'H': ..., 'D': ..., 'A': ...} (atau lowercase / 'home','draw','away')
    maupun tuple/list (odds_h, odds_d, odds_a).
    """
    if isinstance(odds, (list, tuple)):
        if len(odds) != 3:
            raise ValueError("Format list/tuple odds harus berisi tepat 3 angka: (H, D, A).")
        oh, od, oa = float(odds[0]), float(odds[1]), float(odds[2])
    elif isinstance(odds, dict):
        norm = {str(k).strip().lower(): v for k, v in odds.items()}
        oh = float(norm.get("h", norm.get("home", norm.get("b365h", 0.0))))
        od = float(norm.get("d", norm.get("draw", norm.get("b365d", 0.0))))
        oa = float(norm.get("a", norm.get("away", norm.get("b365a", 0.0))))
    else:
        raise TypeError("Parameter `odds` harus berupa dict atau tuple/list berisi 3 angka desimal.")

    if oh <= 1.0 or od <= 1.0 or oa <= 1.0:
        raise ValueError(f"Semua odds desimal harus > 1.0. Diterima: H={oh}, D={od}, A={oa}")

    inv_h, inv_d, inv_a = 1.0 / oh, 1.0 / od, 1.0 / oa
    overround = inv_h + inv_d + inv_a
    return inv_h / overround, inv_d / overround, inv_a / overround


def _apply_overrides(
    home_state: dict[str, Any],
    away_state: dict[str, Any],
    overrides: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, float]]:
    """
    Menerapkan penyesuaian kondisi tim opsional dari UI web.
    Mendukung:
      - nested: {"home": {"elo": 1800, "roll5_pts": 2.4}, "away": {"roll5_gf": 1.8}}
      - flat feature override: {"Home_Roll5_Pts": 2.4, "EloDiff": 50.0}
    """
    h = dict(home_state)
    a = dict(away_state)
    flat_feature_overrides: dict[str, float] = {}

    if not overrides:
        return h, a, flat_feature_overrides

    if "home" in overrides and isinstance(overrides["home"], dict):
        for k, v in overrides["home"].items():
            h[k] = float(v) if k != "last5_results" else v
    if "away" in overrides and isinstance(overrides["away"], dict):
        for k, v in overrides["away"].items():
            a[k] = float(v) if k != "last5_results" else v

    for k, v in overrides.items():
        if k not in ("home", "away") and isinstance(v, (int, float)):
            flat_feature_overrides[k] = float(v)

    return h, a, flat_feature_overrides


def predict_match(
    home_team: str,
    away_team: str,
    odds: dict[str, float] | list[float] | tuple[float, float, float] | None = None,
    overrides: dict[str, Any] | None = None,
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
    max_goals: int = 10,
) -> dict[str, Any]:
    """
    Memprediksi hasil pertandingan EPL menggunakan model Dual Poisson produksi.

    Args:
        home_team     : Nama tim tuan rumah (mis. "Arsenal")
        away_team     : Nama tim tamu (mis. "Liverpool")
        odds          : Opsional odds desimal Bet365, mis. {"H": 2.10, "D": 3.50, "A": 3.40}.
                        Jika None, otomatis menggunakan Model Default (9 fitur).
        overrides     : Opsional penyesuaian kondisi tim/fitur dari panel UI.
        artifacts_dir : Lokasi folder artefak hasil `train_and_export.py`.
        max_goals     : Batas maksimum gol pada matriks probabilitas Poisson (default 10 -> 0..10).

    Returns:
        Dictionary terstruktur siap kirim ke frontend/API.
    """
    if home_team == away_team:
        raise ValueError("Tim tuan rumah dan tim tamu tidak boleh sama.")

    art_resolved = Path(artifacts_dir).resolve()
    mtime_key = (art_resolved / "teams_state.json").stat().st_mtime
    bundle_no_odds, bundle_with_odds, teams_state = _load_artifacts(str(art_resolved), mtime_key)

    if home_team not in teams_state:
        raise KeyError(f"Tim tuan rumah '{home_team}' tidak ditemukan di teams_state.json.")
    if away_team not in teams_state:
        raise KeyError(f"Tim tamu '{away_team}' tidak ditemukan di teams_state.json.")

    h_state, a_state, flat_overrides = _apply_overrides(
        teams_state[home_team], teams_state[away_team], overrides
    )

    feature_map: dict[str, float] = {
        "Home_Roll5_Pts": float(h_state["roll5_pts"]),
        "Away_Roll5_Pts": float(a_state["roll5_pts"]),
        "Home_Roll5_GF": float(h_state["roll5_gf"]),
        "Away_Roll5_GF": float(a_state["roll5_gf"]),
        "Home_Roll5_GA": float(h_state["roll5_ga"]),
        "Away_Roll5_GA": float(a_state["roll5_ga"]),
        "Home_Roll5_SOT": float(h_state["roll5_sot"]),
        "Away_Roll5_SOT": float(a_state["roll5_sot"]),
        "EloDiff": float(h_state["elo"]) - float(a_state["elo"]),
    }

    if odds is not None:
        p_oh, p_od, p_oa = _parse_and_normalize_odds(odds)
        feature_map["Prob_Odds_H"] = p_oh
        feature_map["Prob_Odds_D"] = p_od
        feature_map["Prob_Odds_A"] = p_oa
        bundle = bundle_with_odds
    else:
        bundle = bundle_no_odds

    # Terapkan override level fitur jika diberikan
    for feat_name, feat_val in flat_overrides.items():
        if feat_name in feature_map:
            feature_map[feat_name] = feat_val

    features_order: list[str] = bundle["features"]
    X_vec = np.array([[feature_map[f] for f in features_order]], dtype=float)
    X_scaled = bundle["scaler"].transform(X_vec)

    lam_h = max(float(bundle["poisson_h"].predict(X_scaled)[0]), 1e-6)
    lam_a = max(float(bundle["poisson_a"].predict(X_scaled)[0]), 1e-6)

    # Matriks probabilitas skor Poisson 0..max_goals (dinormalisasi agar total = 1.0)
    goals = np.arange(max_goals + 1)
    p_h_vec = poisson.pmf(goals, lam_h)
    p_a_vec = poisson.pmf(goals, lam_a)
    score_mat = np.outer(p_h_vec, p_a_vec)
    score_mat = score_mat / float(score_mat.sum())

    # Probabilitas 1X2 dalam urutan konsisten H, D, A
    prob_h = float(np.tril(score_mat, k=-1).sum())
    prob_d = float(np.trace(score_mat))
    prob_a = float(np.triu(score_mat, k=1).sum())
    # Normalisasi numerik agar sum persis 1.0
    total_1x2 = prob_h + prob_d + prob_a
    prob_h, prob_d, prob_a = prob_h / total_1x2, prob_d / total_1x2, prob_a / total_1x2

    probs_dict = {"H": prob_h, "D": prob_d, "A": prob_a}
    predicted_outcome = max(CLASSES, key=lambda c: probs_dict[c])

    # Top 3 perkiraan skor paling mungkin
    flat_idx = np.argsort(score_mat.ravel())[::-1][:3]
    top_scores = []
    for idx in flat_idx:
        r, c = divmod(int(idx), max_goals + 1)
        top_scores.append({
            "score": f"{r}-{c}",
            "home_goals": int(r),
            "away_goals": int(c),
            "prob": round(float(score_mat[r, c]), 4),
        })

    # Over 2.5 Goals (r + c >= 3) & BTTS (r >= 1 dan c >= 1)
    r_grid, c_grid = np.meshgrid(goals, goals, indexing="ij")
    over_2_5_prob = float(score_mat[(r_grid + c_grid) >= 3].sum())
    btts_prob = float(score_mat[(r_grid >= 1) & (c_grid >= 1)].sum())

    return {
        "match": {"home_team": home_team, "away_team": away_team},
        "mode": bundle["mode"],
        "classes": CLASSES,
        "probabilities": {
            "H": round(prob_h, 6),
            "D": round(prob_d, 6),
            "A": round(prob_a, 6),
        },
        "probabilities_raw_sum": float(prob_h + prob_d + prob_a),
        "predicted_outcome": predicted_outcome,
        "expected_goals": {
            "lambda_home": round(lam_h, 4),
            "lambda_away": round(lam_a, 4),
        },
        "top_scores": top_scores,
        "over_2_5_prob": round(over_2_5_prob, 4),
        "btts_prob": round(btts_prob, 4),
        "team_comparison": {
            "home": {
                "team": home_team,
                "active_current": bool(h_state.get("active_current", h_state.get("active_2425", True))),
                "active_2425": bool(h_state.get("active_current", h_state.get("active_2425", True))),
                "elo": round(float(h_state["elo"]), 2),
                "strength_score": float(h_state["strength_score"]),
                "roll5_pts": round(float(h_state["roll5_pts"]), 4),
                "roll5_gf": round(float(h_state["roll5_gf"]), 4),
                "roll5_ga": round(float(h_state["roll5_ga"]), 4),
                "roll5_sot": round(float(h_state["roll5_sot"]), 4),
                "last5_results": list(h_state["last5_results"]),
            },
            "away": {
                "team": away_team,
                "active_current": bool(a_state.get("active_current", a_state.get("active_2425", True))),
                "active_2425": bool(a_state.get("active_current", a_state.get("active_2425", True))),
                "elo": round(float(a_state["elo"]), 2),
                "strength_score": float(a_state["strength_score"]),
                "roll5_pts": round(float(a_state["roll5_pts"]), 4),
                "roll5_gf": round(float(a_state["roll5_gf"]), 4),
                "roll5_ga": round(float(a_state["roll5_ga"]), 4),
                "roll5_sot": round(float(a_state["roll5_sot"]), 4),
                "last5_results": list(a_state["last5_results"]),
            },
        },
        "used_features": {f: round(feature_map[f], 4) for f in features_order},
    }


if __name__ == "__main__":
    print("=" * 72)
    print("VERIFIKASI INFERENSI: Arsenal vs Liverpool")
    print("=" * 72)

    # Skenario 1: Tanpa Odds (Model Default 9 fitur)
    res_no_odds = predict_match("Arsenal", "Liverpool")
    sum_no = res_no_odds["probabilities_raw_sum"]
    assert abs(sum_no - 1.0) < 1e-9, f"Total probabilitas tanpa odds != 1.0: {sum_no}"

    print("\n[Skenario 1] Tanpa Odds (Default 9 Fitur):")
    print(json.dumps(res_no_odds, indent=2, ensure_ascii=False))

    # Skenario 2: Dengan Odds (Model Opsional 12 fitur)
    sample_odds = {"H": 2.30, "D": 3.40, "A": 3.10}
    res_with_odds = predict_match("Arsenal", "Liverpool", odds=sample_odds)
    sum_wo = res_with_odds["probabilities_raw_sum"]
    assert abs(sum_wo - 1.0) < 1e-9, f"Total probabilitas dengan odds != 1.0: {sum_wo}"

    print(f"\n[Skenario 2] Dengan Odds {sample_odds} (Opsional 12 Fitur):")
    print(json.dumps(res_with_odds, indent=2, ensure_ascii=False))

    print("\n[OK] Kedua skenario lulus verifikasi (H + D + A == 1.0).")
