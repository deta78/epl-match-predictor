"""
EPL Poisson — Modul Inferensi untuk Aplikasi Web
================================================
Disinkronkan dengan `682024076_1_DS.ipynb` (Poisson [Grid-Tuned] Feat C, 24 fitur, alpha=0.25).
Memuat artefak hasil ekspor (`artifacts/*.joblib` & `artifacts/teams_state.json`)
dan menyediakan fungsi `predict_match(home_team, away_team, odds=None, overrides=None)`.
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
def _load_artifacts(
    artifacts_dir: str, mtime_key: float = 0.0
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    art_path = Path(artifacts_dir)
    bundle_no_odds = joblib.load(art_path / "poisson_no_odds.joblib")
    bundle_with_odds = joblib.load(art_path / "poisson_with_odds.joblib")
    with open(art_path / "teams_state.json", "r", encoding="utf-8") as f:
        teams_state = json.load(f)
    return bundle_no_odds, bundle_with_odds, teams_state


def _parse_and_normalize_odds(
    odds: dict[str, float] | list[float] | tuple[float, float, float]
) -> tuple[float, float, float]:
    """Konversi odds desimal (H, D, A) menjadi probabilitas ter-normalisasi (jumlah = 1)."""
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
    h = dict(home_state)
    a = dict(away_state)
    flat_feature_overrides: dict[str, float] = {}

    if not overrides:
        return h, a, flat_feature_overrides

    if "home" in overrides and isinstance(overrides["home"], dict):
        # Jika SOT diubah melalui slider sementara total shots tidak ikut diubah, sesuaikan proporsional
        orig_sot_h = float(h.get("roll5_sot", 4.0))
        orig_shots_h = float(h.get("roll5_shots", max(orig_sot_h * 2.8, 10.0)))
        for k, v in overrides["home"].items():
            h[k] = float(v) if k != "last5_results" else v
        if "roll5_sot" in overrides["home"] and "roll5_shots" not in overrides["home"]:
            delta_sot = float(h["roll5_sot"]) - orig_sot_h
            h["roll5_shots"] = max(float(h["roll5_sot"]), orig_shots_h + delta_sot * 2.2)

    if "away" in overrides and isinstance(overrides["away"], dict):
        orig_sot_a = float(a.get("roll5_sot", 4.0))
        orig_shots_a = float(a.get("roll5_shots", max(orig_sot_a * 2.8, 10.0)))
        for k, v in overrides["away"].items():
            a[k] = float(v) if k != "last5_results" else v
        if "roll5_sot" in overrides["away"] and "roll5_shots" not in overrides["away"]:
            delta_sot = float(a["roll5_sot"]) - orig_sot_a
            a["roll5_shots"] = max(float(a["roll5_sot"]), orig_shots_a + delta_sot * 2.2)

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
    Memprediksi hasil pertandingan EPL menggunakan model Poisson [Grid-Tuned] (Feat C, 24 fitur)
    sesuai Cell 62 notebook `682024076_1_DS.ipynb`.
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

    elo_h = float(h_state["elo"])
    elo_a = float(a_state["elo"])
    h_pts, a_pts = float(h_state["roll5_pts"]), float(a_state["roll5_pts"])
    h_gf, a_gf = float(h_state["roll5_gf"]), float(a_state["roll5_gf"])
    h_ga, a_ga = float(h_state["roll5_ga"]), float(a_state["roll5_ga"])
    h_shots = float(h_state.get("roll5_shots", float(h_state["roll5_sot"]) * 2.8))
    a_shots = float(a_state.get("roll5_shots", float(a_state["roll5_sot"]) * 2.8))
    h_sot, a_sot = float(h_state["roll5_sot"]), float(a_state["roll5_sot"])

    # Susun 24 fitur FEATS_C identik dengan Cell 62 notebook
    feature_map: dict[str, float] = {
        "elo_home": elo_h,
        "elo_away": elo_a,
        "elo_diff": elo_h - elo_a,
        "home_r5_pts": h_pts,
        "away_r5_pts": a_pts,
        "diff_r5_pts": h_pts - a_pts,
        "home_r5_gf": h_gf,
        "away_r5_gf": a_gf,
        "diff_r5_gf": h_gf - a_gf,
        "home_r5_ga": h_ga,
        "away_r5_ga": a_ga,
        "diff_r5_ga": h_ga - a_ga,
        "home_r5_shots": h_shots,
        "away_r5_shots": a_shots,
        "diff_r5_shots": h_shots - a_shots,
        "home_r5_sot": h_sot,
        "away_r5_sot": a_sot,
        "diff_r5_sot": h_sot - a_sot,
        "home_rest_days": 7.0,
        "away_rest_days": 7.0,
        "diff_rest_days": 0.0,
    }

    if odds is not None:
        p_oh, p_od, p_oa = _parse_and_normalize_odds(odds)
        feature_map["p_h"] = p_oh
        feature_map["p_d"] = p_od
        feature_map["p_a"] = p_oa
        bundle = bundle_with_odds
        mode_out = "with_odds"
    else:
        feature_map["p_h"] = np.nan
        feature_map["p_d"] = np.nan
        feature_map["p_a"] = np.nan
        bundle = bundle_no_odds
        mode_out = "no_odds"

    for feat_name, feat_val in flat_overrides.items():
        if feat_name in feature_map:
            feature_map[feat_name] = feat_val

    features_order: list[str] = bundle["features"]
    X_vec = np.array([[feature_map[f] for f in features_order]], dtype=float)
    if "imputer" in bundle:
        X_clean = bundle["imputer"].transform(X_vec)
    else:
        X_clean = X_vec
    X_scaled = bundle["scaler"].transform(X_clean)

    lam_h = max(float(bundle["poisson_h"].predict(X_scaled)[0]), 1e-6)
    lam_a = max(float(bundle["poisson_a"].predict(X_scaled)[0]), 1e-6)

    goals = np.arange(max_goals + 1)
    p_h_vec = poisson.pmf(goals, lam_h)
    p_a_vec = poisson.pmf(goals, lam_a)
    score_mat = np.outer(p_h_vec, p_a_vec)
    mat_sum = float(score_mat.sum())
    if mat_sum > 0:
        score_mat = score_mat / mat_sum
    else:
        score_mat = np.zeros_like(score_mat)
        if lam_h > lam_a:
            score_mat[-1, 0] = 1.0
        elif lam_a > lam_h:
            score_mat[0, -1] = 1.0
        else:
            score_mat[0, 0] = 1.0

    prob_h = float(np.tril(score_mat, k=-1).sum())
    prob_d = float(np.trace(score_mat))
    prob_a = float(np.triu(score_mat, k=1).sum())
    total_1x2 = prob_h + prob_d + prob_a
    prob_h, prob_d, prob_a = prob_h / total_1x2, prob_d / total_1x2, prob_a / total_1x2

    probs_dict = {"H": prob_h, "D": prob_d, "A": prob_a}
    predicted_outcome = max(CLASSES, key=lambda c: probs_dict[c])

    # Top 3 skor (upto 6 gol per tim sesuai Cell 34 notebook)
    upto = min(6, max_goals + 1)
    sub_joint = np.outer(poisson.pmf(goals[:upto], lam_h), poisson.pmf(goals[:upto], lam_a))
    flat_idx = np.argsort(-sub_joint, axis=None)[:3]
    top_scores = []
    for idx in flat_idx:
        r, c = np.unravel_index(int(idx), sub_joint.shape)
        top_scores.append({
            "score": f"{int(r)}-{int(c)}",
            "home_goals": int(r),
            "away_goals": int(c),
            "prob": round(float(sub_joint[r, c]), 4),
        })

    r_grid, c_grid = np.meshgrid(goals, goals, indexing="ij")
    over_2_5_prob = float(score_mat[(r_grid + c_grid) >= 3].sum())
    btts_prob = float(score_mat[(r_grid >= 1) & (c_grid >= 1)].sum())

    used_features_clean = {
        f: round(float(X_clean[0, i]), 4) for i, f in enumerate(features_order)
    }

    return {
        "match": {"home_team": home_team, "away_team": away_team},
        "mode": mode_out,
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
                "elo": round(elo_h, 2),
                "strength_score": float(h_state["strength_score"]),
                "roll5_pts": round(h_pts, 4),
                "roll5_gf": round(h_gf, 4),
                "roll5_ga": round(h_ga, 4),
                "roll5_shots": round(h_shots, 4),
                "roll5_sot": round(h_sot, 4),
                "last5_results": list(h_state["last5_results"]),
            },
            "away": {
                "team": away_team,
                "active_current": bool(a_state.get("active_current", a_state.get("active_2425", True))),
                "active_2425": bool(a_state.get("active_current", a_state.get("active_2425", True))),
                "elo": round(elo_a, 2),
                "strength_score": float(a_state["strength_score"]),
                "roll5_pts": round(a_pts, 4),
                "roll5_gf": round(a_gf, 4),
                "roll5_ga": round(a_ga, 4),
                "roll5_shots": round(a_shots, 4),
                "roll5_sot": round(a_sot, 4),
                "last5_results": list(a_state["last5_results"]),
            },
        },
        "used_features": used_features_clean,
    }


if __name__ == "__main__":
    for ht, at in [("Arsenal", "Chelsea"), ("Liverpool", "Man City"), ("Man United", "Tottenham")]:
        res = predict_match(ht, at)
        p = res["probabilities"]
        xg = res["expected_goals"]
        print(f"{ht} vs {at}: H={p['H']:.1%}, D={p['D']:.1%}, A={p['A']:.1%} | lam={xg['lambda_home']:.2f}-{xg['lambda_away']:.2f}")
