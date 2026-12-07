"""
Prediksi Pertandingan Liga Inggris — Aplikasi Web Streamlit (Dark Theme)
========================================================================
Menggunakan modul inferensi `predict.py` dan artefak model Dual Poisson
(`artifacts/poisson_no_odds.joblib`, `artifacts/poisson_with_odds.joblib`,
dan `artifacts/teams_state.json`).
"""

from __future__ import annotations

import base64
import csv
import json
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from predict import predict_match

BLANK_ICON = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)

st.set_page_config(
    page_title="Prediksi Pertandingan Liga Inggris",
    page_icon=BLANK_ICON,
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
TEAMS_STATE_PATH = BASE_DIR / "artifacts" / "teams_state.json"
MATCHUP_ODDS_PATH = BASE_DIR / "artifacts" / "matchup_odds.json"
MODEL_PARAMS_PATH = BASE_DIR / "artifacts" / "model_params.json"
ANALYTICS_SUMMARY_PATH = BASE_DIR / "artifacts" / "analytics_summary.json"
DATASET_CSV_PATH = BASE_DIR / "EPL_2018_2027_under_1mb.csv"
LOGOS_DIR = BASE_DIR / "assets" / "logos"

TEAM_META: dict[str, tuple[str, str, str]] = {
    "Arsenal": ("ARS", "#EF0107", "#FFFFFF"),
    "Aston Villa": ("AVL", "#670E36", "#FFFFFF"),
    "Bournemouth": ("BOU", "#DA291C", "#FFFFFF"),
    "Brentford": ("BRE", "#E30613", "#FFFFFF"),
    "Brighton": ("BHA", "#0057B8", "#FFFFFF"),
    "Burnley": ("BUR", "#6C1D45", "#FFFFFF"),
    "Cardiff": ("CAR", "#0070B5", "#FFFFFF"),
    "Chelsea": ("CHE", "#034694", "#FFFFFF"),
    "Coventry": ("COV", "#5BC2E7", "#0F172A"),
    "Crystal Palace": ("CRY", "#1B458F", "#FFFFFF"),
    "Everton": ("EVE", "#003399", "#FFFFFF"),
    "Fulham": ("FUL", "#334155", "#FFFFFF"),
    "Huddersfield": ("HUD", "#0E63AD", "#FFFFFF"),
    "Hull": ("HUL", "#F59E0B", "#0F172A"),
    "Ipswich": ("IPS", "#0044A9", "#FFFFFF"),
    "Leeds": ("LEE", "#1D428A", "#FFFFFF"),
    "Leicester": ("LEI", "#003090", "#FFFFFF"),
    "Liverpool": ("LIV", "#C8102E", "#FFFFFF"),
    "Luton": ("LUT", "#F78F1E", "#FFFFFF"),
    "Man City": ("MCI", "#6CABDD", "#0F172A"),
    "Man United": ("MUN", "#DA291C", "#FFFFFF"),
    "Newcastle": ("NEW", "#334155", "#FFFFFF"),
    "Norwich": ("NOR", "#00A650", "#FFFFFF"),
    "Nott'm Forest": ("NFO", "#DD0000", "#FFFFFF"),
    "Sheffield United": ("SHU", "#EE2737", "#FFFFFF"),
    "Southampton": ("SOU", "#D71920", "#FFFFFF"),
    "Sunderland": ("SUN", "#EB172B", "#FFFFFF"),
    "Tottenham": ("TOT", "#1E293B", "#FFFFFF"),
    "Watford": ("WAT", "#FBEE23", "#0F172A"),
    "West Brom": ("WBA", "#122F67", "#FFFFFF"),
    "West Ham": ("WHU", "#7A263A", "#FFFFFF"),
    "Wolves": ("WOL", "#FDB913", "#0F172A"),
}


# (primary_signature_color, secondary_signature_color) — warna ciri khas resmi masing-masing klub
# Jika kedua tim memiliki warna utama dari keluarga warna yang sama (mis. Merah vs Merah atau Biru vs Biru),
# maka tim tamu otomatis menggunakan warna ciri khas keduanya (secondary crest/kit color).
TEAM_COLORS: dict[str, tuple[str, str]] = {
    "Arsenal": ("#EF0107", "#EAB308"),          # Cannon Red / Gold-Yellow
    "Aston Villa": ("#7A1E48", "#67B7E1"),      # Claret / Villa Sky Blue
    "Bournemouth": ("#DA291C", "#F59E0B"),      # Cherries Red / Gold Accent
    "Brentford": ("#E30613", "#FBBF24"),        # Bees Red / Bee Amber-Yellow
    "Brighton": ("#0057B8", "#FACC15"),         # Seagulls Royal Blue / Gold Beak
    "Burnley": ("#6C1D45", "#8FD3F4"),          # Clarets / Sky Blue
    "Cardiff": ("#0070B5", "#EF4444"),          # Bluebirds Blue / Welsh Dragon Red
    "Chelsea": ("#034694", "#EAB308"),          # Chelsea Royal Blue / Lion Gold
    "Coventry": ("#5BC2E7", "#FACC15"),         # Sky Blues Sky Blue / Gold Accent
    "Crystal Palace": ("#1B458F", "#C4122E"),   # Eagles Blue / Palace Red
    "Everton": ("#003399", "#F59E0B"),          # Everton Royal Blue / Amber-Gold
    "Fulham": ("#F8FAFC", "#CC0000"),           # Cottagers Lilywhite / Fulham Red
    "Huddersfield": ("#0E63AD", "#FACC15"),     # Terriers Blue / Gold Crest
    "Hull": ("#F59E0B", "#F8FAFC"),             # Tigers Amber-Gold / White Accent
    "Ipswich": ("#3A64A3", "#DE2C37"),          # Tractor Boys Blue / Punch Red
    "Leeds": ("#FFCD00", "#1D428A"),            # Leeds Yellow / Leeds Royal Blue
    "Leicester": ("#0053A0", "#FDBE11"),        # Foxes Blue / Foxes Gold
    "Liverpool": ("#C8102E", "#00B2A9"),        # Liverpool Red / Liverbird Teal-Green
    "Luton": ("#F78F1E", "#1E3A8A"),            # Hatters Orange / Navy Blue
    "Man City": ("#6CABDD", "#F43F5E"),         # City Sky Blue / Lancashire Rose Red
    "Man United": ("#DA291C", "#FBE122"),       # Red Devils Red / Devil Gold-Yellow
    "Newcastle": ("#E2E8F0", "#00B6F1"),        # Magpies White-Silver / Crest Sky Blue
    "Norwich": ("#00A650", "#FFF200"),          # Canaries Green / Canaries Yellow
    "Nott'm Forest": ("#DD0000", "#F8FAFC"),    # Garibaldi Red / Forest White
    "Sheffield United": ("#EE2737", "#FACC15"), # Blades Red / Crossed Swords Gold
    "Southampton": ("#D71920", "#FACC15"),      # Saints Red / Halo Gold
    "Sunderland": ("#EB172B", "#F8FAFC"),       # Black Cats Red / Sunderland White
    "Tottenham": ("#F8FAFC", "#38BDF8"),        # Spurs Lilywhite / Navy-Blue Accent
    "Watford": ("#FBEE23", "#ED2127"),          # Hornets Yellow / Hornets Red
    "West Brom": ("#1D428A", "#E2E8F0"),        # Baggies Navy-Blue / White Stripes
    "West Ham": ("#7A263A", "#1BB1E7"),         # Irons Claret / Irons Sky Blue
    "Wolves": ("#FDB913", "#EF4444"),           # Wolves Old Gold / Red-Orange Accent
}


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _color_distance(c1: str, c2: str) -> float:
    """Menghitung jarak persepsi warna (weighted Euclidean RGB)."""
    r1, g1, b1 = _hex_to_rgb(c1)
    r2, g2, b2 = _hex_to_rgb(c2)
    rmean = (r1 + r2) / 2.0
    dr, dg, db = r1 - r2, g1 - g2, b1 - b2
    return (((2 + rmean / 256.0) * dr * dr) + 4 * dg * dg + ((2 + (255 - rmean) / 256.0) * db * db)) ** 0.5


def _color_family(hex_color: str) -> str:
    """Mengelompokkan warna ke dalam keluarga warna agar warna sejenis (mis. sesama merah/biru) tidak bentrok."""
    r, g, b = _hex_to_rgb(hex_color)
    if r > 200 and g > 200 and b > 200:
        return "white"
    if r > 200 and g > 150 and b < 80:
        return "yellow_gold"
    if r > 200 and 90 <= g <= 165 and b < 60:
        return "orange"
    if g > 140 and g > r and g > b:
        return "green"
    if b > 170 and g > 130 and r < 150:
        return "sky_cyan"
    if r > 100 and b < 110 and g < 80:
        return "red_claret"
    if b > 110 and b > r:
        return "blue"
    return "other"


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    r, g, b = _hex_to_rgb(hex_color)
    return f"rgba({r}, {g}, {b}, {alpha})"


def _tint_on_slate(hex_color: str, alpha: float = 0.40) -> str:
    """Mencampur warna klub di atas dasar gelap #1E293B agar teks putih di dalam bar selalu tajam."""
    r, g, b = _hex_to_rgb(hex_color)
    base_r, base_g, base_b = 30, 41, 59
    eff_alpha = 0.26 if _color_family(hex_color) == "white" else alpha
    rb = round(base_r * (1.0 - eff_alpha) + r * eff_alpha)
    gb = round(base_g * (1.0 - eff_alpha) + g * eff_alpha)
    bb = round(base_b * (1.0 - eff_alpha) + b * eff_alpha)
    return f"#{rb:02X}{gb:02X}{bb:02X}"


def _round_pct_triplet(c_h: int, c_d: int, c_a: int) -> tuple[int, int, int]:
    """Membulatkan 3 angka ke persentase bulat yang dijamin berjumlah tepat 100%."""
    total = c_h + c_d + c_a
    if total <= 0:
        return 0, 0, 0
    raw = [(c_h * 100.0) / total, (c_d * 100.0) / total, (c_a * 100.0) / total]
    floors = [int(x) for x in raw]
    rem = 100 - sum(floors)
    order = sorted(range(3), key=lambda i: (raw[i] - floors[i], raw[i]), reverse=True)
    for idx in order[:rem]:
        floors[idx] += 1
    return floors[0], floors[1], floors[2]


def resolve_match_colors(home_team: str, away_team: str) -> tuple[str, str]:
    """
    Mengembalikan (home_color, away_color) sesuai warna ciri khas tim.
    Jika warna utama kedua tim sama/mirip (satu keluarga warna atau jarak RGB dekat),
    tim tamu otomatis memakai warna ciri khas keduanya.
    """
    h_prim, _ = TEAM_COLORS.get(home_team, ("#10B981", "#34D399"))
    a_prim, a_alt = TEAM_COLORS.get(away_team, ("#3B82F6", "#FACC15"))

    same_family = _color_family(h_prim) == _color_family(a_prim)
    too_close = _color_distance(h_prim, a_prim) < 175

    if same_family or too_close:
        if _color_family(h_prim) != _color_family(a_alt) and _color_distance(h_prim, a_alt) >= 145:
            return h_prim, a_alt
        for fallback in ("#FACC15", "#38BDF8", "#10B981", "#F43F5E", "#F8FAFC"):
            if _color_family(h_prim) != _color_family(fallback) and _color_distance(h_prim, fallback) >= 170:
                return h_prim, fallback
    return h_prim, a_prim


@st.cache_data
def _load_json_cached(path_str: str, mtime: float) -> dict[str, Any]:
    with open(path_str, "r", encoding="utf-8") as f:
        return json.load(f)


def load_teams_state() -> dict[str, Any]:
    return _load_json_cached(str(TEAMS_STATE_PATH), TEAMS_STATE_PATH.stat().st_mtime)


def load_matchup_odds() -> dict[str, dict[str, Any]]:
    if MATCHUP_ODDS_PATH.exists():
        return _load_json_cached(str(MATCHUP_ODDS_PATH), MATCHUP_ODDS_PATH.stat().st_mtime)
    return {}


def load_model_params() -> dict[str, Any]:
    if MODEL_PARAMS_PATH.exists():
        return _load_json_cached(str(MODEL_PARAMS_PATH), MODEL_PARAMS_PATH.stat().st_mtime)
    return {}


def load_analytics_summary() -> dict[str, Any]:
    if ANALYTICS_SUMMARY_PATH.exists():
        return _load_json_cached(str(ANALYTICS_SUMMARY_PATH), ANALYTICS_SUMMARY_PATH.stat().st_mtime)
    return {}


@st.cache_data
def _load_h2h_index_cached(csv_path_str: str, mtime: float) -> dict[str, dict[str, Any]]:
    """Membangun indeks rekor pertemuan (Head-to-Head) antar semua pasangan klub dari CSV."""
    index: dict[str, dict[str, Any]] = {}
    with open(csv_path_str, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ht = (row.get("HomeTeam") or "").strip()
            at = (row.get("AwayTeam") or "").strip()
            ftr = (row.get("FTR") or "").strip()
            if not ht or not at or ftr not in ("H", "D", "A"):
                continue

            try:
                hg = int(float(row["FTHG"]))
                ag = int(float(row["FTAG"]))
            except (KeyError, ValueError, TypeError):
                hg, ag = 0, 0

            raw_date = (row.get("Date") or "").strip()
            parts = raw_date.split("/")
            if len(parts) == 3:
                d_str, m_str, y_str = parts
                iso_date = f"{int(y_str):04d}-{int(m_str):02d}-{int(d_str):02d}"
            else:
                iso_date = raw_date

            t1, t2 = (ht, at) if ht < at else (at, ht)
            pair_key = f"{t1}|{t2}"
            rec = index.get(pair_key)
            if rec is None:
                rec = {
                    "matches": 0,
                    "t1_wins": 0,
                    "t2_wins": 0,
                    "draws": 0,
                    "t1_goals": 0,
                    "t2_goals": 0,
                    "last_match": None,
                }
                index[pair_key] = rec

            rec["matches"] += 1
            if ftr == "D":
                rec["draws"] += 1
            elif (ftr == "H" and ht == t1) or (ftr == "A" and at == t1):
                rec["t1_wins"] += 1
            else:
                rec["t2_wins"] += 1

            if ht == t1:
                rec["t1_goals"] += hg
                rec["t2_goals"] += ag
            else:
                rec["t1_goals"] += ag
                rec["t2_goals"] += hg

            prev_last = rec["last_match"]
            if prev_last is None or iso_date >= prev_last["iso_date"]:
                rec["last_match"] = {
                    "iso_date": iso_date,
                    "home": ht,
                    "away": at,
                    "hg": hg,
                    "ag": ag,
                }
    return index


def load_h2h_index() -> dict[str, dict[str, Any]]:
    if DATASET_CSV_PATH.exists():
        return _load_h2h_index_cached(str(DATASET_CSV_PATH), DATASET_CSV_PATH.stat().st_mtime)
    return {}


def get_h2h_stats(
    home_team: str,
    away_team: str,
    h2h_index: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Mengambil statistik Head-to-Head terarah untuk pasangan (home_team, away_team)."""
    t1, t2 = (home_team, away_team) if home_team < away_team else (away_team, home_team)
    rec = h2h_index.get(f"{t1}|{t2}")
    if not rec or rec["matches"] == 0:
        return {
            "total": 0,
            "home_wins": 0,
            "draws": 0,
            "away_wins": 0,
            "home_goals": 0,
            "away_goals": 0,
            "pct_h": 0,
            "pct_d": 0,
            "pct_a": 0,
            "bar_w_h": 0.0,
            "bar_w_d": 0.0,
            "bar_w_a": 0.0,
            "last_match": None,
        }

    total = int(rec["matches"])
    if home_team == t1:
        h_wins, a_wins = int(rec["t1_wins"]), int(rec["t2_wins"])
        h_goals, a_goals = int(rec["t1_goals"]), int(rec["t2_goals"])
    else:
        h_wins, a_wins = int(rec["t2_wins"]), int(rec["t1_wins"])
        h_goals, a_goals = int(rec["t2_goals"]), int(rec["t1_goals"])
    draws = int(rec["draws"])
    pct_h, pct_d, pct_a = _round_pct_triplet(h_wins, draws, a_wins)

    return {
        "total": total,
        "home_wins": h_wins,
        "draws": draws,
        "away_wins": a_wins,
        "home_goals": h_goals,
        "away_goals": a_goals,
        "pct_h": pct_h,
        "pct_d": pct_d,
        "pct_a": pct_a,
        "bar_w_h": (h_wins * 100.0) / total,
        "bar_w_d": (draws * 100.0) / total,
        "bar_w_a": (a_wins * 100.0) / total,
        "last_match": rec["last_match"],
    }


MONTHS_ID = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "Mei", 6: "Jun",
    7: "Jul", 8: "Agu", 9: "Sep", 10: "Okt", 11: "Nov", 12: "Des",
}


def fmt_date_id(iso_date: str) -> str:
    """Format tanggal YYYY-MM-DD menjadi '23 Nov 2026'."""
    try:
        y, m, d = (int(x) for x in iso_date.split("-"))
        return f"{d:02d} {MONTHS_ID.get(m, '')} {y}"
    except Exception:
        return iso_date


def get_match_odds_info(
    home_team: str,
    away_team: str,
    teams_state: dict[str, Any],
    matchup_odds: dict[str, dict[str, Any]],
    latest_season_label: str = "2026/27",
) -> dict[str, Any]:
    """
    Mengambil data odds B365 asli khusus musim terbaru (2026/27) jika kedua tim sudah bertemu.
    Jika kedua tim belum bertemu di musim terbaru, dihitungkan estimasi pasar otomatis
    berbasis kekuatan Elo terbaru musim ini (bukan memakai odds usang musim lalu).
    """
    key = f"{home_team}|{away_team}"
    if key in matchup_odds:
        rec = matchup_odds[key]
        date_label = fmt_date_id(rec["date"])
        return {
            "H": float(rec["H"]),
            "D": float(rec["D"]),
            "A": float(rec["A"]),
            "is_historical": True,
            "source_label": f"Data asli Bet365 Musim {rec['season']} ({date_label})",
        }

    # Estimasi pasar otomatis berbasis kekuatan Elo terbaru (Musim 2026/27)
    h_info = teams_state[home_team]
    a_info = teams_state[away_team]
    elo_h = float(h_info["elo"])
    elo_a = float(a_info["elo"])
    exp_h = 1.0 / (1.0 + 10.0 ** ((elo_a - (elo_h + 50.0)) / 400.0))
    p_d = max(0.14, min(0.28, 0.28 * ((4.0 * exp_h * (1.0 - exp_h)) ** 0.5)))
    p_h = (1.0 - p_d) * exp_h
    p_a = (1.0 - p_d) * (1.0 - exp_h)
    overround = 1.052  # margin standar pasar ~5.2%

    both_active = bool(h_info.get("active_current", h_info.get("active_2425", True))) and bool(
        a_info.get("active_current", a_info.get("active_2425", True))
    )
    est_label = (
        f"Estimasi kekuatan Musim {latest_season_label} (belum bertemu musim ini)"
        if both_active
        else f"Estimasi kekuatan tim (tidak bertemu di Musim {latest_season_label})"
    )
    return {
        "H": round(max(1.05, 1.0 / (p_h * overround)), 2),
        "D": round(max(2.20, 1.0 / (p_d * overround)), 2),
        "A": round(max(1.05, 1.0 / (p_a * overround)), 2),
        "is_historical": False,
        "source_label": est_label,
    }


def fmt_id(val: float, decimals: int = 1) -> str:
    """Format angka desimal dengan koma (gaya Indonesia)."""
    return f"{val:.{decimals}f}".replace(".", ",")


def render_html(raw_html: str) -> None:
    """Render HTML murni tanpa terpotong aturan indentasi 4-spasi Markdown."""
    cleaned = "\n".join(line.strip() for line in raw_html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


@st.cache_data
def get_team_logo_b64(team: str) -> str | None:
    """Membaca file logo PNG lokal dari folder assets/logos dan mengubahnya ke Base64."""
    fname = team.lower().replace("'", "").replace(" ", "_") + ".png"
    logo_path = LOGOS_DIR / fname
    if logo_path.exists():
        return base64.b64encode(logo_path.read_bytes()).decode("ascii")
    return None


def team_badge_html(team: str, size: int = 28) -> str:
    b64 = get_team_logo_b64(team)
    if b64:
        return (
            f'<img src="data:image/png;base64,{b64}" alt="{team}" '
            f'style="width:{size}px;height:{size}px;object-fit:contain;flex-shrink:0;'
            f'vertical-align:middle;filter:drop-shadow(0 1px 3px rgba(0,0,0,0.45));" />'
        )
    code, bg, fg = TEAM_META.get(team, (team[:3].upper(), "#7C3AED", "#FFFFFF"))
    font_size = max(9, int(size * 0.34))
    return (
        f'<span style="display:inline-flex;align-items:center;justify-content:center;'
        f'width:{size}px;height:{size}px;border-radius:9999px;background:{bg};color:{fg};'
        f'font-size:{font_size}px;font-weight:800;letter-spacing:-0.02em;flex-shrink:0;'
        f'box-shadow:0 1px 3px rgba(0,0,0,0.4);border:1px solid rgba(255,255,255,0.12);">{code}</span>'
    )


def last5_badges_html(results: list[str]) -> str:
    color_map = {
        "M": ("#10B981", "#FFFFFF"),
        "S": ("#475569", "#F8FAFC"),
        "K": ("#EF4444", "#FFFFFF"),
    }
    pills = [
        f'<span class="form-pill" style="background:{color_map.get(r, ("#475569", "#FFFFFF"))[0]};'
        f'color:{color_map.get(r, ("#475569", "#FFFFFF"))[1]};">{r}</span>'
        for r in results
    ]
    return '<div class="form-badges">' + "".join(pills) + "</div>"


def build_narrative(
    res: dict[str, Any],
    odds_used: bool,
    home_color: str = "#10B981",
    away_color: str = "#3B82F6",
) -> dict[str, str]:
    """Menyusun ringkasan dan 3 kartu alasan dinamis dari hasil inferensi model."""
    home = res["match"]["home_team"]
    away = res["match"]["away_team"]
    p_h = res["probabilities"]["H"]
    p_a = res["probabilities"]["A"]
    lam_h = res["expected_goals"]["lambda_home"]
    lam_a = res["expected_goals"]["lambda_away"]
    over25 = res["over_2_5_prob"]
    btts = res["btts_prob"]

    hc = res["team_comparison"]["home"]
    ac = res["team_comparison"]["away"]

    elo_diff = hc["elo"] - ac["elo"]
    h_wins = hc["last5_results"].count("M")
    a_wins = ac["last5_results"].count("M")
    margin = p_h - p_a

    if margin >= 0.10:
        badge_text = "Tuan Rumah Lebih Diunggulkan"
        badge_bg, badge_fg, badge_dot = _hex_to_rgba(home_color, 0.18), home_color, home_color
        headline = f"{home} Lebih Diunggulkan Menang"
    elif (-margin) >= 0.10:
        badge_text = "Tim Tamu Lebih Diunggulkan"
        badge_bg, badge_fg, badge_dot = _hex_to_rgba(away_color, 0.18), away_color, away_color
        headline = f"{away} Lebih Diunggulkan Menang"
    else:
        badge_text = "Laga Diprediksi Ketat"
        badge_bg, badge_fg, badge_dot = "rgba(148, 163, 184, 0.15)", "#CBD5E1", "#94A3B8"
        headline = (
            f"Laga Ketat, {home} Sedikit Lebih Berpeluang"
            if p_h >= p_a
            else f"Laga Ketat, {away} Sedikit Lebih Berpeluang"
        )

    if margin >= 0.10:
        fav_sentence = (
            f"{home} lebih dijagokan menang (bersyarat tidak seri) karena bermain di kandang sendiri"
            + (" dengan rating kekuatan tim yang lebih tinggi" if elo_diff > 25 else " meski kekuatan kedua tim relatif berimbang")
            + (" dan tren 5 laga terakhir yang lebih stabil." if hc["roll5_pts"] >= ac["roll5_pts"] else ".")
        )
    elif margin <= -0.10:
        fav_sentence = (
            f"{away} tetap lebih diunggulkan menang meski bermain tandang karena kualitas kekuatan tim"
            + (" dan performa 5 laga terakhirnya lebih meyakinkan." if ac["roll5_pts"] > hc["roll5_pts"] else " yang unggul atas tuan rumah.")
        )
    else:
        fav_sentence = (
            f"Pertandingan antara {home} dan {away} diprediksi berlangsung sangat ketat karena selisih peluang menang keduanya tipis."
        )

    if btts >= 0.55:
        goal_sentence = (
            f" Kedua tim sama-sama berpeluang mencetak gol (BTTS {btts*100:.0f}%) dengan estimasi total {fmt_id(lam_h + lam_a, 2)} gol."
        )
    elif over25 < 0.45:
        goal_sentence = (
            f" Laga cenderung berjalan taktis dengan perkiraan gol terbatas (Over 2.5 hanya {over25*100:.0f}%)."
        )
    else:
        goal_sentence = (
            f" Model memperkirakan {home} mencetak sekitar {fmt_id(lam_h, 2)} gol dan {away} sekitar {fmt_id(lam_a, 2)} gol."
        )

    odds_note = " Penilaian peluang dari pasar (odds) juga ikut diperhitungkan dalam hasil prediksi ini." if odds_used else ""
    summary = fav_sentence + goal_sentence + odds_note

    if abs(elo_diff) <= 35:
        card1 = (
            f"Bermain di hadapan pendukung sendiri memberi dorongan ekstra bagi {home} "
            f"yang tingkat kekuatannya hampir setara dengan {away} ({hc['strength_score']:.0f} vs {ac['strength_score']:.0f})."
        )
    elif elo_diff > 35:
        card1 = (
            f"Selain keuntungan bermain di kandang, {home} juga unggul dari sisi kekuatan tim "
            f"(skor {hc['strength_score']:.0f}/100 dibanding {away} {ac['strength_score']:.0f}/100)."
        )
    else:
        card1 = (
            f"Meski {home} bermain di kandang, {away} memiliki tingkat kekuatan tim lebih tinggi "
            f"({ac['strength_score']:.0f}/100 dibanding {hc['strength_score']:.0f}/100)."
        )

    if hc["roll5_pts"] > ac["roll5_pts"] + 0.15:
        card2 = (
            f"{home} meraih {h_wins} kemenangan dari 5 laga terakhir (rata-rata {fmt_id(hc['roll5_pts'], 1)} poin/laga), "
            f"lebih konsisten dibanding {away} ({a_wins} menang, {fmt_id(ac['roll5_pts'], 1)} poin/laga)."
        )
    elif ac["roll5_pts"] > hc["roll5_pts"] + 0.15:
        card2 = (
            f"{away} tampil lebih stabil dengan {a_wins} kemenangan dari 5 laga terakhir ({fmt_id(ac['roll5_pts'], 1)} poin/laga), "
            f"unggul atas {home} ({h_wins} menang, {fmt_id(hc['roll5_pts'], 1)} poin/laga)."
        )
    else:
        card2 = (
            f"Tren 5 laga terakhir kedua tim cukup berimbang: {home} mencatat {h_wins} kemenangan ({fmt_id(hc['roll5_pts'], 1)} poin/laga) "
            f"dan {away} mencatat {a_wins} kemenangan ({fmt_id(ac['roll5_pts'], 1)} poin/laga)."
        )

    avg_gf_both = (hc["roll5_gf"] + ac["roll5_gf"]) / 2
    if avg_gf_both >= 1.6 and over25 >= 0.52:
        card3 = (
            f"Produktivitas kedua tim cukup tajam ({fmt_id(hc['roll5_gf'])} dan {fmt_id(ac['roll5_gf'])} gol/laga), "
            f"sehingga laga diprediksi berjalan terbuka dengan peluang >2 gol sebesar {over25*100:.0f}%."
        )
    elif hc["roll5_ga"] <= 1.0 and ac["roll5_ga"] <= 1.0:
        card3 = (
            f"Kedua tim memiliki lini pertahanan rapat (kebobolan {fmt_id(hc['roll5_ga'])} dan {fmt_id(ac['roll5_ga'])} gol/laga), "
            f"membuat peluang gol besar lebih terkendali."
        )
    else:
        card3 = (
            f"{home} mencetak rata-rata {fmt_id(hc['roll5_gf'])} gol/laga (kebobolan {fmt_id(hc['roll5_ga'])}), "
            f"sementara {away} mencetak {fmt_id(ac['roll5_gf'])} gol/laga (kebobolan {fmt_id(ac['roll5_ga'])})."
        )

    return {
        "badge_text": badge_text,
        "badge_bg": badge_bg,
        "badge_fg": badge_fg,
        "badge_dot": badge_dot,
        "headline": headline,
        "summary": summary,
        "card1": card1,
        "card2": card2,
        "card3": card3,
    }


# ---------------------------------------------------------------------------
# Custom CSS — Dark Mode
# ---------------------------------------------------------------------------
render_html(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        color: #F8FAFC;
    }

    .stApp {
        background-color: #0B0F19;
        background-image: radial-gradient(ellipse 80% 45% at 50% -15%, rgba(124, 58, 237, 0.16), transparent);
        overflow-x: hidden;
    }

    .block-container {
        max-width: 1180px;
        padding-top: 1.6rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
    }

    .page-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        flex-wrap: wrap;
        gap: 0.75rem;
        margin-bottom: 1.15rem;
    }
    .page-title {
        font-size: 1.75rem;
        font-weight: 800;
        color: #F8FAFC;
        letter-spacing: -0.025em;
        line-height: 1.15;
    }
    .page-subtitle {
        font-size: 0.88rem;
        color: #94A3B8;
        margin-top: 0.25rem;
        line-height: 1.45;
    }
    .snapshot-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        background: rgba(139, 92, 246, 0.15);
        color: #DDD6FE;
        padding: 0.42rem 0.9rem;
        border-radius: 9999px;
        font-size: 0.77rem;
        font-weight: 700;
        border: 1px solid rgba(139, 92, 246, 0.35);
    }
    .swap-spacer {
        height: 26px;
    }
    .status-note {
        text-align: right;
        font-size: 0.78rem;
        color: #64748B;
        padding-top: 0.35rem;
    }
    .odds-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.65rem;
        text-align: center;
    }
    .odds-item {
        background: #111827;
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 0.55rem 0.5rem;
    }
    .pred-headline {
        font-size: 1.45rem;
        font-weight: 800;
        color: #F8FAFC;
        letter-spacing: -0.02em;
        line-height: 1.25;
        margin: 0.55rem 0 0.9rem 0;
    }
    .prob-legend {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.65rem;
        font-size: 0.82rem;
        font-weight: 700;
    }
    .prob-legend-item {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        color: #E2E8F0;
    }
    .prob-item-left {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
    }
    .form-badges {
        display: inline-flex;
        gap: 6px;
        align-items: center;
    }
    .form-pill {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 26px;
        height: 26px;
        border-radius: 9999px;
        font-size: 11px;
        font-weight: 700;
        flex-shrink: 0;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {
        background: transparent;
        height: 0.5rem;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #111827 !important;
        border: 1px solid #1E293B !important;
        border-radius: 16px !important;
        padding: 1.25rem 1.5rem !important;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35);
        margin-bottom: 1rem;
    }

    div[data-baseweb="select"] > div {
        background-color: #1E293B !important;
        border: 1px solid #334155 !important;
        border-radius: 12px !important;
        min-height: 46px !important;
        font-weight: 600 !important;
        color: #F8FAFC !important;
        transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }
    div[data-baseweb="select"] > div:hover {
        border-color: #475569 !important;
    }
    div[data-baseweb="select"] > div:focus-within {
        border-color: #8B5CF6 !important;
        box-shadow: 0 0 0 2px rgba(139, 92, 246, 0.25) !important;
    }

    button[kind="secondary"] {
        background-color: #1E293B !important;
        color: #E2E8F0 !important;
        border: 1px solid #334155 !important;
        border-radius: 12px !important;
        height: 46px !important;
        font-weight: 600 !important;
    }
    button[kind="secondary"]:hover {
        background-color: #334155 !important;
        border-color: #475569 !important;
        color: #FFFFFF !important;
    }

    div[data-testid="stExpander"] {
        border: none !important;
        background: transparent !important;
        box-shadow: none !important;
    }
    div[data-testid="stExpander"] details {
        border: none !important;
        background: transparent !important;
    }
    div[data-testid="stExpander"] summary {
        padding: 0.2rem 0 !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        color: #94A3B8 !important;
    }
    div[data-testid="stExpander"] summary:hover {
        color: #DDD6FE !important;
    }

    .epl-card {
        background: #111827;
        border: 1px solid #1E293B;
        border-radius: 16px;
        padding: 1.5rem 1.75rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35);
        margin-bottom: 1.15rem;
    }

    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.9rem;
        margin-top: 1.15rem;
    }
    .kb-kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.85rem;
        margin: 0.85rem 0 1.1rem 0;
    }
    .kb-kpi-card {
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 0.95rem 1.05rem;
    }
    .kb-kpi-lbl {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94A3B8;
    }
    .kb-kpi-val {
        font-size: 1.35rem;
        font-weight: 800;
        color: #F8FAFC;
        margin-top: 0.25rem;
        letter-spacing: -0.02em;
    }
    .kb-kpi-sub {
        font-size: 0.74rem;
        color: #94A3B8;
        margin-top: 0.22rem;
        line-height: 1.35;
    }
    .tier-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.85rem;
        margin: 0.5rem 0 1rem 0;
    }
    .tier-card {
        background: #0F172A;
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 0.9rem 1rem;
    }
    .insight-box {
        background: rgba(124, 58, 237, 0.10);
        border: 1px solid rgba(139, 92, 246, 0.30);
        border-left: 4px solid #8B5CF6;
        border-radius: 10px;
        padding: 0.85rem 1.05rem;
        margin-top: 0.75rem;
        font-size: 0.83rem;
        color: #E2E8F0;
        line-height: 1.55;
    }
    .section-kicker {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        font-size: 0.73rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #A78BFA;
        margin-bottom: 0.2rem;
    }
    .section-heading {
        font-size: 1.2rem;
        font-weight: 800;
        color: #F8FAFC;
        letter-spacing: -0.015em;
        margin-bottom: 0.2rem;
    }
    .score-chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.45rem;
    }
    .score-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.32rem;
        background: #111827;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 0.26rem 0.55rem;
        font-size: 0.78rem;
        font-weight: 700;
        color: #F8FAFC;
    }
    .cond-note {
        margin-top: 0.7rem;
        font-size: 0.76rem;
        color: #94A3B8;
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 0.45rem 0.75rem;
    }
    @media (max-width: 900px) {
        .kb-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        .tier-grid { grid-template-columns: 1fr; }
        .kpi-grid { grid-template-columns: 1fr; }
    }
    .kpi-box {
        border-radius: 12px;
        padding: 1.1rem 1.2rem;
        border: 1px solid #1E293B;
        background: #1E293B;
        position: relative;
    }
    .kpi-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.4rem;
    }
    .kpi-label {
        font-size: 0.8rem;
        font-weight: 600;
        color: #94A3B8;
    }
    .kpi-value {
        font-size: 1.18rem;
        font-weight: 800;
        color: #F8FAFC;
        line-height: 1.25;
        margin-bottom: 0.35rem;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #94A3B8;
        line-height: 1.4;
    }
    .kpi-sub strong {
        color: #E2E8F0;
    }

    .reason-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 1rem;
        margin-top: 1.1rem;
    }
    .reason-box {
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1rem 1.15rem;
    }
    .reason-head {
        margin-bottom: 0.45rem;
    }
    .reason-title {
        font-size: 0.85rem;
        font-weight: 700;
        color: #F8FAFC;
    }
    .reason-text {
        font-size: 0.8rem;
        color: #CBD5E1;
        line-height: 1.5;
    }

    .comp-row {
        display: grid;
        grid-template-columns: 1fr 1.35fr 1fr;
        grid-template-areas: "left center right";
        align-items: center;
        padding: 0.9rem 0;
        border-top: 1px solid #1E293B;
        gap: 0.75rem;
    }
    .comp-row.header-row {
        border-top: none;
        padding-top: 0.25rem;
        padding-bottom: 0.9rem;
    }
    .comp-left {
        grid-area: left;
        display: flex;
        align-items: center;
        justify-content: flex-start;
        gap: 0.6rem;
        min-width: 0;
    }
    .comp-center {
        grid-area: center;
        text-align: center;
        min-width: 0;
    }
    .comp-right {
        grid-area: right;
        display: flex;
        align-items: center;
        justify-content: flex-end;
        gap: 0.6rem;
        min-width: 0;
    }
    .comp-team-meta {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        min-width: 0;
    }
    .comp-team-meta.right {
        flex-direction: row-reverse;
    }
    .comp-team-name {
        font-size: 0.95rem;
        font-weight: 800;
        color: #F8FAFC;
        line-height: 1.2;
    }
    .comp-role-pill {
        font-size: 0.7rem;
        font-weight: 700;
        padding: 0.18rem 0.55rem;
        border-radius: 6px;
        white-space: nowrap;
    }
    .comp-metric-title {
        font-size: 0.84rem;
        font-weight: 700;
        color: #F8FAFC;
    }
    .comp-metric-sub {
        font-size: 0.73rem;
        color: #64748B;
        margin-top: 2px;
    }
    .comp-val {
        font-size: 0.96rem;
        font-weight: 800;
        color: #E2E8F0;
    }
    .comp-val.home-win { color: #34D399; }
    .comp-val.away-win { color: #60A5FA; }

    .strength-bar-wrap {
        width: 120px;
        height: 7px;
        background: #1E293B;
        border-radius: 9999px;
        overflow: hidden;
        flex-shrink: 0;
    }

    .h2h-wrap {
        display: grid;
        grid-template-columns: 165px minmax(0, 1fr) 165px;
        grid-template-rows: auto auto;
        grid-template-areas:
            "home total away"
            "home bar   away";
        align-items: start;
        gap: 0 0.25rem;
        margin-top: 0.5rem;
    }
    .h2h-team-col {
        display: flex;
        flex-direction: column;
        align-items: center;
        text-align: center;
        padding-top: 43px;
        min-width: 0;
    }
    .h2h-team-col.h2h-home { grid-area: home; }
    .h2h-team-col.h2h-away { grid-area: away; }
    .h2h-logo-box {
        width: 72px;
        height: 72px;
        border-radius: 14px;
        background: #1E293B;
        border: 1px solid #334155;
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 3px 10px rgba(0, 0, 0, 0.28);
        flex-shrink: 0;
    }
    .h2h-team-name {
        font-size: 0.92rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-top: 0.55rem;
        line-height: 1.25;
        word-break: break-word;
    }
    .h2h-team-pct {
        font-size: 0.86rem;
        font-weight: 600;
        color: #94A3B8;
        margin-top: 0.15rem;
    }
    .h2h-total-head {
        grid-area: total;
        height: 52px;
        margin-bottom: 8px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: flex-end;
    }
    .h2h-total-num {
        font-size: 1.6rem;
        font-weight: 800;
        color: #F8FAFC;
        line-height: 1.05;
        letter-spacing: -0.02em;
    }
    .h2h-total-lbl {
        font-size: 0.84rem;
        font-weight: 500;
        color: #94A3B8;
        margin-top: 2px;
    }
    .h2h-bar-block {
        grid-area: bar;
        display: flex;
        flex-direction: column;
        width: 100%;
        min-width: 0;
    }
    .h2h-bar-row {
        display: flex;
        align-items: center;
        height: 38px;
        width: 100%;
    }
    .h2h-conn {
        width: 30px;
        height: 2px;
        background: #475569;
        flex-shrink: 0;
    }
    .h2h-conn.left { margin-right: 8px; }
    .h2h-conn.right { margin-left: 8px; }
    .h2h-bar-track {
        flex: 1;
        height: 38px;
        border-radius: 7px;
        overflow: hidden;
        display: flex;
        background: #1E293B;
        border: 1px solid #334155;
    }
    .h2h-seg {
        height: 100%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.85rem;
        font-weight: 800;
        color: #F8FAFC;
        text-shadow: 0 1px 2px rgba(0, 0, 0, 0.45);
        white-space: nowrap;
        overflow: hidden;
        transition: width 0.3s ease;
    }
    .h2h-seg + .h2h-seg {
        border-left: 2px solid #111827;
    }
    .h2h-under-bar {
        position: relative;
        margin-left: 38px;
        margin-right: 38px;
        min-height: 64px;
    }
    .h2h-wins-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding-top: 7px;
        font-size: 0.85rem;
        font-weight: 600;
        color: #CBD5E1;
    }
    .h2h-draw-callout {
        position: absolute;
        top: 0;
        transform: translateX(-50%);
        display: flex;
        flex-direction: column;
        align-items: center;
        text-align: center;
    }
    .h2h-draw-stem {
        width: 2px;
        height: 22px;
        background: #475569;
        margin-bottom: 4px;
    }
    .h2h-footer {
        margin-top: 0.95rem;
        padding-top: 0.75rem;
        border-top: 1px solid #1E293B;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.5rem;
        font-size: 0.77rem;
        color: #94A3B8;
    }

    @media (max-width: 900px) {
        .kpi-grid, .reason-grid {
            grid-template-columns: 1fr;
            gap: 0.75rem;
        }
    }

    @media (max-width: 768px) {
        .block-container {
            padding-top: 1rem !important;
            padding-bottom: 2rem !important;
            padding-left: 0.85rem !important;
            padding-right: 0.85rem !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            padding: 1rem !important;
            border-radius: 14px !important;
        }
        .epl-card {
            padding: 1.15rem 1rem;
            border-radius: 14px;
            margin-bottom: 0.95rem;
        }
        .page-title {
            font-size: 1.35rem;
        }
        .page-subtitle {
            font-size: 0.81rem;
        }
        .snapshot-pill {
            font-size: 0.72rem;
            padding: 0.34rem 0.75rem;
        }
        .pred-headline {
            font-size: 1.18rem;
            margin: 0.5rem 0 0.75rem 0;
        }

        /* Head-to-Head Mobile: Logo kiri & kanan di atas, bar full-width di bawah */
        .h2h-wrap {
            grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr);
            grid-template-areas:
                "home total away"
                "bar  bar   bar";
            align-items: center;
            gap: 0.8rem 0.45rem;
            margin-top: 0.75rem;
        }
        .h2h-team-col {
            padding-top: 0;
        }
        .h2h-logo-box {
            width: 56px;
            height: 56px;
            border-radius: 12px;
        }
        .h2h-logo-box img,
        .h2h-logo-box > span {
            width: 36px !important;
            height: 36px !important;
        }
        .h2h-team-name {
            font-size: 0.82rem;
            margin-top: 0.4rem;
        }
        .h2h-team-pct {
            font-size: 0.78rem;
        }
        .h2h-total-head {
            height: auto;
            margin-bottom: 0;
            padding: 0 0.3rem;
            justify-content: center;
        }
        .h2h-total-num {
            font-size: 1.45rem;
        }
        .h2h-total-lbl {
            font-size: 0.76rem;
        }
        .h2h-conn {
            display: none;
        }
        .h2h-bar-track, .h2h-bar-row {
            height: 34px;
        }
        .h2h-seg {
            font-size: 0.79rem;
        }
        .h2h-under-bar {
            margin-left: 0;
            margin-right: 0;
            min-height: 60px;
        }
        .h2h-wins-row {
            font-size: 0.8rem;
        }
        .h2h-footer {
            flex-direction: column;
            align-items: flex-start;
            gap: 0.3rem;
            font-size: 0.74rem;
        }

        /* Perbandingan Tim Mobile: Judul metrik di atas, nilai Kiri vs Kanan sejajar di bawah */
        .comp-row {
            grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
            grid-template-areas:
                "center center"
                "left   right";
            padding: 0.8rem 0;
            gap: 0.45rem 0.55rem;
        }
        .comp-row.header-row {
            padding-bottom: 0.8rem;
            gap: 0.6rem 0.5rem;
        }
        .comp-left {
            justify-content: flex-start;
            gap: 0.45rem;
        }
        .comp-right {
            justify-content: flex-end;
            gap: 0.45rem;
        }
        .comp-row.header-row .comp-left img,
        .comp-row.header-row .comp-right img,
        .comp-row.header-row .comp-left > span,
        .comp-row.header-row .comp-right > span {
            width: 28px !important;
            height: 28px !important;
        }
        .comp-team-meta {
            display: flex;
            flex-direction: column;
            align-items: flex-start;
            gap: 2px;
        }
        .comp-team-meta.right {
            flex-direction: column;
            align-items: flex-end;
            text-align: right;
        }
        .comp-team-name {
            font-size: 0.84rem;
        }
        .comp-role-pill {
            font-size: 0.64rem;
            padding: 0.12rem 0.42rem;
        }
        .comp-val {
            font-size: 0.88rem;
        }
        .form-badges {
            gap: 4px;
        }
        .form-pill {
            width: 22px;
            height: 22px;
            font-size: 10px;
        }
        .comp-left.strength-side {
            flex-direction: column;
            align-items: flex-start;
            gap: 0.32rem;
        }
        .comp-right.strength-side {
            flex-direction: column-reverse;
            align-items: flex-end;
            gap: 0.32rem;
        }
        .strength-bar-wrap {
            width: 100%;
            max-width: 130px;
        }
    }

    @media (max-width: 640px) {
        .swap-spacer {
            display: none;
        }
        .status-note {
            text-align: left;
            padding-top: 0.1rem;
        }
        .prob-legend {
            flex-direction: column;
            align-items: stretch;
            gap: 0.38rem;
        }
        .prob-legend-item {
            display: flex;
            justify-content: space-between;
            width: 100%;
        }
        .prob-dash {
            display: none;
        }
        .odds-grid {
            grid-template-columns: 1fr;
            gap: 0.45rem;
            text-align: left;
        }
        .odds-item {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.5rem 0.75rem;
        }
    }
    </style>
    """
)


# ---------------------------------------------------------------------------
# Load Data Tim & State Awal
# ---------------------------------------------------------------------------
teams_state = load_teams_state()
matchup_odds = load_matchup_odds()
model_params = load_model_params()
analytics_summary = load_analytics_summary()
h2h_index = load_h2h_index()
ds_summary = model_params.get("dataset_summary", {})
team_cluster_map = {
    t["team"]: t for t in analytics_summary.get("clustering", {}).get("teams", [])
}

active_teams = sorted(
    [t for t, info in teams_state.items() if info.get("active_current", info.get("active_2425"))]
)
latest_season_label = ds_summary.get("latest_season") or next(
    (info.get("active_season") for info in teams_state.values() if info.get("active_season")),
    "2026/27",
)
latest_iso_date = ds_summary.get("latest_match_date") or max(
    (info.get("last_match_date", "") for info in teams_state.values()),
    default="2026-11-23",
)
latest_date_label = fmt_date_id(latest_iso_date)
seasons_range_label = ds_summary.get("seasons_range", "2018/19-2026/27").replace("-", "–")
trained_seasons_label = ds_summary.get("trained_seasons", "2019/20-2026/27").replace("-", "–")
latest_season_matches = int(ds_summary.get("latest_season_matches", 380))
snapshot_prefix = (
    f"Musim {latest_season_label} Berjalan"
    if latest_season_matches < 380
    else f"Akhir Musim {latest_season_label}"
)

if "home_team" not in st.session_state:
    st.session_state.home_team = "Arsenal" if "Arsenal" in active_teams else active_teams[0]
if "away_team" not in st.session_state:
    st.session_state.away_team = "Liverpool" if "Liverpool" in active_teams else active_teams[1]


def swap_teams() -> None:
    st.session_state.home_team, st.session_state.away_team = (
        st.session_state.away_team,
        st.session_state.home_team,
    )


# ---------------------------------------------------------------------------
# Header Atas
# ---------------------------------------------------------------------------
render_html(
    f"""
    <div class="page-header">
        <div>
            <div class="page-title">
                Analitik &amp; Prediksi Liga Primer Inggris
            </div>
            <div class="page-subtitle">
                Knowledge base performa klub 5 musim terakhir dan prediksi biner (Menang Kandang vs Menang Tandang) berbasis Model Dual Poisson.
            </div>
        </div>
        <div style="display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap;">
            <div class="snapshot-pill" style="background:rgba(16,185,129,0.14);color:#6EE7B7;border-color:rgba(16,185,129,0.32);">
                <span style="width:7px;height:7px;border-radius:9999px;background:#10B981;display:inline-block;flex-shrink:0;"></span>
                <span>Model 2 Kelas: H vs A (Tanpa Seri)</span>
            </div>
            <div class="snapshot-pill">
                <span style="width:7px;height:7px;border-radius:9999px;background:#A78BFA;display:inline-block;flex-shrink:0;"></span>
                <span>Snapshot Data: {snapshot_prefix} ({latest_date_label})</span>
            </div>
        </div>
    </div>
    """
)


# ---------------------------------------------------------------------------
# BAGIAN 1: Knowledge Base — Data Analytics & Business Insight (5 Musim)
# ---------------------------------------------------------------------------
if analytics_summary:
    kpi5 = analytics_summary["kpi_5y"]
    cl_data = analytics_summary["clustering"]
    up_cmp = analytics_summary["model_upgrade_comparison"]
    v3 = up_cmp["v3_class"]
    v2 = up_cmp["v2_binary"]

    with st.container(border=True):
        render_html(
            f"""
            <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:0.6rem;">
                <div>
                    <div class="section-kicker">KNOWLEDGE BASE &amp; DATA STORYTELLING</div>
                    <div class="section-heading">Peta Kekuatan &amp; Analitik Liga Inggris ({analytics_summary['window_label']})</div>
                    <div style="font-size:0.83rem;color:#94A3B8;">
                        Ringkasan pola gol, segmentasi klaster klub, dan performa 5 musim penuh terakhir sebelum masuk ke simulasi prediksi laga.
                    </div>
                </div>
                <span style="font-size:0.74rem;font-weight:700;color:#CBD5E1;background:#1E293B;border:1px solid #334155;padding:0.28rem 0.7rem;border-radius:9999px;">
                    {f"{kpi5['total_matches']:,}".replace(",", ".")} Laga &middot; {kpi5['n_teams_5y']} Klub
                </span>
            </div>
            <div class="kb-kpi-grid">
                <div class="kb-kpi-card">
                    <div class="kb-kpi-lbl">Rata-rata Gol / Laga</div>
                    <div class="kb-kpi-val" style="color:#34D399;">{fmt_id(kpi5['avg_total_goals'], 2)} Gol</div>
                    <div class="kb-kpi-sub">Kandang <strong>{fmt_id(kpi5['avg_home_goals'], 2)}</strong> vs Tandang <strong>{fmt_id(kpi5['avg_away_goals'], 2)}</strong> &middot; Over 2,5: {fmt_id(kpi5['over_2_5_pct'], 1)}%</div>
                </div>
                <div class="kb-kpi-card">
                    <div class="kb-kpi-lbl">Keunggulan Kandang (Non-Seri)</div>
                    <div class="kb-kpi-val" style="color:#60A5FA;">{fmt_id(kpi5['home_win_pct_binary'], 1)}% H vs {fmt_id(kpi5['away_win_pct_binary'], 1)}% A</div>
                    <div class="kb-kpi-sub">Dari {f"{kpi5['non_draw_matches']:,}".replace(",", ".")} laga penentu ({fmt_id(kpi5['draw_pct'], 1)}% laga seri historis disisihkan)</div>
                </div>
                <div class="kb-kpi-card">
                    <div class="kb-kpi-lbl">Clustering Tim (K-Means k=3)</div>
                    <div class="kb-kpi-val" style="color:#FBBF24;">3 Tier Kekuatan</div>
                    <div class="kb-kpi-sub">Silhouette <strong>{fmt_id(cl_data['silhouette_score'], 2)}</strong> &middot; Davies-Bouldin <strong>{fmt_id(cl_data['davies_bouldin_score'], 2)}</strong></div>
                </div>
                <div class="kb-kpi-card">
                    <div class="kb-kpi-lbl">Dampak Model Biner (Uji 26/27)</div>
                    <div class="kb-kpi-val" style="color:#C4B5FD;">Akurasi {fmt_id(v2['accuracy'], 1)}%</div>
                    <div class="kb-kpi-sub">Macro F1 <strong>{fmt_id(v2['macro_f1'], 2)}</strong> (naik dari {fmt_id(v3['macro_f1'], 2)}) &middot; Log Loss {fmt_id(v2['log_loss'], 3)}</div>
                </div>
            </div>
            """
        )

        tab_cl, tab_trend, tab_perf = st.tabs([
            "Clustering Tim (5 Musim)",
            "Tren Gol & Keunggulan Kandang",
            "Performa Tim & Evaluasi Model",
        ])

        with tab_cl:
            tier_cards_html = []
            for prof in cl_data["profiles"]:
                samples = ", ".join(prof["sample_teams"])
                tier_cards_html.append(
                    f"""
                    <div class="tier-card" style="border-top:3px solid {prof['cluster_color']};">
                        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;">
                            <span style="font-size:0.8rem;font-weight:800;color:{prof['cluster_color']};">{prof['cluster_label']}</span>
                            <span style="font-size:0.72rem;font-weight:700;color:#CBD5E1;background:#1E293B;padding:0.12rem 0.5rem;border-radius:9999px;">{prof['n_teams']} Klub</span>
                        </div>
                        <div style="font-size:0.78rem;color:#E2E8F0;margin-top:0.45rem;line-height:1.5;">
                            Poin: <strong>{fmt_id(prof['avg_pts'], 2)}</strong>/laga &middot;
                            Gol: <strong>{fmt_id(prof['avg_gf'], 2)}</strong> &middot;
                            Kebobolan: <strong>{fmt_id(prof['avg_ga'], 2)}</strong> &middot;
                            Menang: <strong>{fmt_id(prof['avg_win_rate'], 1)}%</strong>
                        </div>
                        <div style="font-size:0.74rem;color:#94A3B8;margin-top:0.35rem;">
                            Contoh: {samples}
                        </div>
                    </div>
                    """
                )
            render_html(f'<div class="tier-grid">{"".join(tier_cards_html)}</div>')

            df_cl = pd.DataFrame(cl_data["teams"])
            tier_domain = [p["cluster_label"] for p in cl_data["profiles"]]
            tier_colors = [p["cluster_color"] for p in cl_data["profiles"]]

            scatter = (
                alt.Chart(df_cl)
                .mark_circle(opacity=0.9, stroke="#0F172A", strokeWidth=1.2)
                .encode(
                    x=alt.X(
                        "gf_per_game:Q",
                        title="Rata-rata Cetak Gol / Laga (Serangan → Lebih Tajam)",
                        scale=alt.Scale(zero=False, padding=12),
                    ),
                    y=alt.Y(
                        "ga_per_game:Q",
                        title="Rata-rata Kebobolan / Laga (Pertahanan ↑ Lebih Rapat)",
                        scale=alt.Scale(zero=False, reverse=True, padding=12),
                    ),
                    size=alt.Size("win_rate:Q", title="Win Rate (%)", scale=alt.Scale(range=[90, 420]), legend=None),
                    color=alt.Color(
                        "cluster_label:N",
                        title="Klaster Tim",
                        scale=alt.Scale(domain=tier_domain, range=tier_colors),
                        legend=alt.Legend(orient="top", title=None, labelColor="#CBD5E1", labelLimit=260),
                    ),
                    tooltip=[
                        alt.Tooltip("team:N", title="Klub"),
                        alt.Tooltip("cluster_label:N", title="Klaster"),
                        alt.Tooltip("seasons_played:Q", title="Musim Tampil"),
                        alt.Tooltip("pts_per_game:Q", title="Poin/Laga", format=".2f"),
                        alt.Tooltip("gf_per_game:Q", title="Gol/Laga", format=".2f"),
                        alt.Tooltip("ga_per_game:Q", title="Kebobolan/Laga", format=".2f"),
                        alt.Tooltip("win_rate:Q", title="Win Rate (%)", format=".1f"),
                        alt.Tooltip("elo_latest:Q", title="Elo Terkini", format=".1f"),
                    ],
                )
            )
            labels = (
                alt.Chart(df_cl)
                .mark_text(align="left", dx=9, dy=-4, fontSize=11, fontWeight="bold")
                .encode(
                    x="gf_per_game:Q",
                    y="ga_per_game:Q",
                    text="team:N",
                    color=alt.Color("cluster_label:N", scale=alt.Scale(domain=tier_domain, range=tier_colors), legend=None),
                )
            )
            cl_chart = (
                (scatter + labels)
                .properties(height=340)
                .configure(background="transparent")
                .configure_view(strokeWidth=0, fill="#0F172A")
                .configure_axis(
                    labelColor="#94A3B8",
                    titleColor="#CBD5E1",
                    gridColor="#1E293B",
                    domainColor="#334155",
                )
            )
            st.altair_chart(cl_chart, width="stretch")

            t1_p = cl_data["profiles"][0]
            t3_p = cl_data["profiles"][2]
            render_html(
                f"""
                <div class="insight-box">
                    <strong>Business Insight (Clustering 5 Musim):</strong> Pemetaan K-Means memisahkan Liga Inggris secara tegas menjadi 3 kasta
                    (Silhouette <strong>{fmt_id(cl_data['silhouette_score'], 2)}</strong>). Hanya <strong>{t1_p['n_teams']} klub elit</strong>
                    ({', '.join(t1_p['sample_teams'])}) yang konsisten berada di kuadran kanan-atas dengan serangan tajam
                    (&gt;<strong>{fmt_id(t1_p['avg_gf'], 2)} gol/laga</strong>) sekaligus pertahanan di bawah 1 kebobolan/laga.
                    Sebaliknya, {t3_p['n_teams']} klub Tier 3 kebobolan rata-rata <strong>{fmt_id(t3_p['avg_ga'], 2)} gol/laga</strong>
                    (selisih lebih dari 1 gol dibanding Tier 1), menjelaskan mengapa duel lintas tier sangat mudah diprediksi oleh model.
                </div>
                """
            )

        with tab_trend:
            df_tr = pd.DataFrame(analytics_summary["season_trends"])
            df_goals_long = df_tr.melt(
                id_vars=["season", "avg_total_goals"],
                value_vars=["avg_home_goals", "avg_away_goals"],
                var_name="Kategori",
                value_name="RataGol",
            )
            df_goals_long["Kategori"] = df_goals_long["Kategori"].map({
                "avg_home_goals": "Gol Kandang",
                "avg_away_goals": "Gol Tandang",
            })

            c_tr1, c_tr2 = st.columns([1.35, 1.0], gap="medium")
            with c_tr1:
                goal_bar = (
                    alt.Chart(df_goals_long)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X("season:N", title="Musim", sort=None),
                        xOffset="Kategori:N",
                        y=alt.Y("RataGol:Q", title="Rata-rata Gol / Laga", scale=alt.Scale(domain=[0, 2.2])),
                        color=alt.Color(
                            "Kategori:N",
                            scale=alt.Scale(domain=["Gol Kandang", "Gol Tandang"], range=["#10B981", "#38BDF8"]),
                            legend=alt.Legend(orient="top", title=None, labelColor="#CBD5E1"),
                        ),
                        tooltip=[
                            alt.Tooltip("season:N", title="Musim"),
                            alt.Tooltip("Kategori:N", title="Tipe"),
                            alt.Tooltip("RataGol:Q", title="Rata-rata Gol", format=".2f"),
                            alt.Tooltip("avg_total_goals:Q", title="Total Gol/Laga", format=".2f"),
                        ],
                    )
                    .properties(height=280, title=alt.TitleParams("Rata-rata Gol Kandang vs Tandang per Musim", color="#E2E8F0", fontSize=13))
                    .configure(background="transparent")
                    .configure_view(strokeWidth=0, fill="#0F172A")
                    .configure_axis(labelColor="#94A3B8", titleColor="#CBD5E1", gridColor="#1E293B", domainColor="#334155")
                )
                st.altair_chart(goal_bar, width="stretch")

            with c_tr2:
                df_win_long = df_tr.melt(
                    id_vars=["season", "non_draw_matches"],
                    value_vars=["pct_h_binary", "pct_a_binary"],
                    var_name="Hasil",
                    value_name="Persen",
                )
                df_win_long["Hasil"] = df_win_long["Hasil"].map({
                    "pct_h_binary": "Menang Kandang (H)",
                    "pct_a_binary": "Menang Tandang (A)",
                })
                win_line = (
                    alt.Chart(df_win_long)
                    .mark_line(point=True, strokeWidth=2.5)
                    .encode(
                        x=alt.X("season:N", title="Musim", sort=None),
                        y=alt.Y("Persen:Q", title="Proporsi Non-Seri (%)", scale=alt.Scale(domain=[30, 70])),
                        color=alt.Color(
                            "Hasil:N",
                            scale=alt.Scale(domain=["Menang Kandang (H)", "Menang Tandang (A)"], range=["#10B981", "#F43F5E"]),
                            legend=alt.Legend(orient="top", title=None, labelColor="#CBD5E1"),
                        ),
                        tooltip=[
                            alt.Tooltip("season:N", title="Musim"),
                            alt.Tooltip("Hasil:N", title="Hasil"),
                            alt.Tooltip("Persen:Q", title="Persentase (%)", format=".1f"),
                            alt.Tooltip("non_draw_matches:Q", title="Laga Non-Seri"),
                        ],
                    )
                    .properties(height=280, title=alt.TitleParams("Tren Menang Kandang vs Tandang (Non-Seri)", color="#E2E8F0", fontSize=13))
                    .configure(background="transparent")
                    .configure_view(strokeWidth=0, fill="#0F172A")
                    .configure_axis(labelColor="#94A3B8", titleColor="#CBD5E1", gridColor="#1E293B", domainColor="#334155")
                )
                st.altair_chart(win_line, width="stretch")

            top_sc_chips = "".join(
                f'<span class="score-chip">{s["score"]} <span style="color:#94A3B8;font-weight:600;">({fmt_id(s["pct"], 1)}%)</span></span>'
                for s in analytics_summary["top_common_scores_5y"]
            )
            render_html(
                f"""
                <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:0.5rem;margin-top:0.25rem;">
                    <span style="font-size:0.78rem;font-weight:700;color:#CBD5E1;">Skor Tersering (5 Musim Terakhir):</span>
                    <div class="score-chip-row" style="margin-top:0;">{top_sc_chips}</div>
                </div>
                <div class="insight-box">
                    <strong>Business Insight (Keunggulan Kandang &amp; Dasar Dual Poisson):</strong> Kecuali anomali musim pandemi 2020/21 tanpa penonton,
                    tim tuan rumah konsisten mencetak lebih banyak gol (<strong>{fmt_id(kpi5['avg_home_goals'], 2)}</strong> vs <strong>{fmt_id(kpi5['avg_away_goals'], 2)}</strong>)
                    dan memenangkan <strong>{fmt_id(kpi5['home_win_pct_binary'], 1)}%</strong> laga penentu dalam 5 musim terakhir.
                    Fakta inilah yang menjadi landasan ilmiah pemodelan <strong>Dual Poisson</strong> (gol kandang &amp; tandang dimodelkan terpisah).
                </div>
                """
            )

        with tab_perf:
            metric_choice = st.radio(
                "Pilih metrik peringkat 12 klub teratas (5 musim penuh terakhir):",
                options=[
                    "Rata-rata Poin / Laga",
                    "Produktivitas Gol / Laga",
                    "Pertahanan Terbaik (Kebobolan Terendah)",
                    "Rating Elo Terkini",
                ],
                horizontal=True,
                key="kb_perf_metric",
            )
            df_pf = pd.DataFrame(cl_data["teams"])
            if metric_choice == "Rata-rata Poin / Laga":
                col_m, asc, x_lbl, fmt_m = "pts_per_game", False, "Rata-rata Poin / Laga", ".2f"
            elif metric_choice == "Produktivitas Gol / Laga":
                col_m, asc, x_lbl, fmt_m = "gf_per_game", False, "Rata-rata Cetak Gol / Laga", ".2f"
            elif metric_choice == "Pertahanan Terbaik (Kebobolan Terendah)":
                col_m, asc, x_lbl, fmt_m = "ga_per_game", True, "Rata-rata Kebobolan / Laga (Lebih Kecil = Lebih Rapat)", ".2f"
            else:
                col_m, asc, x_lbl, fmt_m = "elo_latest", False, "Rating Kekuatan Elo Terkini", ".1f"

            df_top = df_pf.sort_values(col_m, ascending=asc).head(12)
            tier_domain = [p["cluster_label"] for p in cl_data["profiles"]]
            tier_colors = [p["cluster_color"] for p in cl_data["profiles"]]

            perf_bar = (
                alt.Chart(df_top)
                .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
                .encode(
                    y=alt.Y("team:N", sort=df_top["team"].tolist(), title=None),
                    x=alt.X(f"{col_m}:Q", title=x_lbl),
                    color=alt.Color(
                        "cluster_label:N",
                        scale=alt.Scale(domain=tier_domain, range=tier_colors),
                        legend=alt.Legend(orient="top", title=None, labelColor="#CBD5E1"),
                    ),
                    tooltip=[
                        alt.Tooltip("team:N", title="Klub"),
                        alt.Tooltip("cluster_label:N", title="Klaster"),
                        alt.Tooltip(f"{col_m}:Q", title=metric_choice, format=fmt_m),
                        alt.Tooltip("win_rate:Q", title="Win Rate (%)", format=".1f"),
                    ],
                )
                .properties(height=320)
                .configure(background="transparent")
                .configure_view(strokeWidth=0, fill="#0F172A")
                .configure_axis(labelColor="#CBD5E1", titleColor="#CBD5E1", gridColor="#1E293B", domainColor="#334155")
            )
            st.altair_chart(perf_bar, width="stretch")

            render_html(
                f"""
                <div class="insight-box">
                    <strong>Dampak Penyederhanaan Model (Revisi 2 Kelas H vs A Tanpa Seri):</strong>
                    Dengan menyisihkan kelas seri yang bersifat acak pada data pemodelan (uji musim 2026/27),
                    <strong>Akurasi meningkat dari {fmt_id(v3['accuracy'], 2)}% menjadi {fmt_id(v2['accuracy'], 2)}%</strong>,
                    <strong>Macro F1 melonjak dari {fmt_id(v3['macro_f1'], 2)} menjadi {fmt_id(v2['macro_f1'], 2)}</strong>,
                    <strong>Macro Recall mencapai {fmt_id(v2['macro_recall'], 2)}</strong>, dan
                    <strong>Log Loss turun dari {fmt_id(v3['log_loss'], 3)} menjadi {fmt_id(v2['log_loss'], 3)}</strong>
                    (ROC AUC <strong>{fmt_id(v2['roc_auc'], 3)}</strong>).
                </div>
                """
            )


# ---------------------------------------------------------------------------
# BAGIAN 2: Simulasi & Prediksi Pertandingan (Model Biner H vs A)
# ---------------------------------------------------------------------------
render_html(
    """
    <div style="margin:0.35rem 0 0.65rem 0;">
        <div class="section-kicker">SIMULASI &amp; PREDIKSI PERTANDINGAN</div>
        <div class="section-heading">Prediksi Peluang Menang Kandang (H) vs Menang Tandang (A)</div>
    </div>
    """
)


# ---------------------------------------------------------------------------
# Kartu 1: Pemilihan Tim & Panel Opsional (Kondisi Tim / Odds)
# ---------------------------------------------------------------------------
team_options = active_teams
if st.session_state.home_team not in team_options:
    st.session_state.home_team = team_options[0]
if st.session_state.away_team not in team_options:
    st.session_state.away_team = team_options[1] if len(team_options) > 1 else team_options[0]

with st.container(border=True):
    c_home, c_swap, c_away = st.columns([4.65, 0.7, 4.65], gap="small")
    preview_h_color, preview_a_color = resolve_match_colors(
        st.session_state.home_team, st.session_state.away_team
    )

    with c_home:
        h_badge = team_badge_html(st.session_state.home_team, size=24)
        render_html(
            f"""
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:4px;margin-bottom:0.3rem;">
                <span style="display:inline-flex;align-items:center;gap:7px;font-size:0.8rem;font-weight:600;color:#CBD5E1;">
                    {h_badge} Tuan Rumah (Kandang)
                </span>
                <span style="font-size:0.75rem;font-weight:700;color:{preview_h_color};">Main di Kandang</span>
            </div>
            """
        )
        st.selectbox(
            "Tuan Rumah",
            options=team_options,
            key="home_team",
            label_visibility="collapsed",
        )

    with c_swap:
        render_html('<div class="swap-spacer"></div>')
        st.button(
            "⇄",
            on_click=swap_teams,
            help="Tukar tim tuan rumah dan tim tamu",
            width="stretch",
        )

    with c_away:
        a_badge = team_badge_html(st.session_state.away_team, size=24)
        render_html(
            f"""
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:4px;margin-bottom:0.3rem;">
                <span style="display:inline-flex;align-items:center;gap:7px;font-size:0.8rem;font-weight:600;color:#CBD5E1;">
                    {a_badge} Tim Tamu (Tandang)
                </span>
                <span style="font-size:0.75rem;font-weight:700;color:{preview_a_color};">Main Tandang</span>
            </div>
            """
        )
        st.selectbox(
            "Tim Tamu",
            options=team_options,
            key="away_team",
            label_visibility="collapsed",
        )

    render_html('<hr style="margin:0.85rem 0 0.55rem 0;border:none;border-top:1px solid #1E293B;">')

    home_team = st.session_state.home_team
    away_team = st.session_state.away_team
    h_default = teams_state[home_team]
    a_default = teams_state[away_team]

    odds_input: dict[str, float] | None = None
    overrides_input: dict[str, Any] | None = None

    exp_col, status_col = st.columns([3.2, 1.8])
    with exp_col:
        with st.expander("Pengaturan Tambahan & Simulasi (Opsional)", expanded=False):
            tab_odds, tab_cond = st.tabs(["Peluang Pasar (Odds)", "Simulasi Kondisi Tim"])

            with tab_odds:
                st.caption(
                    f"Menggabungkan data peluang pasar (bursa Bet365 fokus **Musim {latest_season_label}**) untuk mempertajam akurasi prediksi "
                    "(**semakin kecil angkanya, semakin dijagokan hasil tersebut**)."
                )
                use_odds = st.toggle(
                    "Sertakan data peluang pasar dalam perhitungan prediksi",
                    value=False,
                    help=f"Mengisi fitur peluang pasar Bet365 Musim {latest_season_label} pada Model Poisson (24 Fitur) (atau estimasi kekuatan Musim {latest_season_label} jika belum bertemu musim ini).",
                )
                if use_odds:
                    odds_info = get_match_odds_info(
                        home_team, away_team, teams_state, matchup_odds, latest_season_label=latest_season_label
                    )
                    odd_h = odds_info["H"]
                    odd_d = odds_info["D"]
                    odd_a = odds_info["A"]
                    source_note = odds_info["source_label"]
                    pill_style = (
                        "color:#DDD6FE;background:rgba(139,92,246,0.16);border:1px solid rgba(139,92,246,0.3);"
                        if odds_info["is_historical"]
                        else "color:#BAE6FD;background:rgba(14,165,233,0.14);border:1px solid rgba(56,189,248,0.32);"
                    )

                    custom_odds = st.checkbox(
                        "Ubah angka peluang pasar secara manual (khusus simulasi)",
                        value=False,
                        help="Secara bawaan angka diambil otomatis dari Musim 2026/27. Centang jika ingin menguji angka peluang pasar sendiri.",
                    )

                    if custom_odds:
                        oc1, oc2, oc3 = st.columns(3)
                        with oc1:
                            odd_h = st.number_input(
                                f"{home_team} Menang (Kandang)",
                                min_value=1.01,
                                max_value=50.0,
                                value=float(odds_info["H"]),
                                step=0.05,
                                format="%.2f",
                                key=f"odd_h_{home_team}_{away_team}",
                            )
                        with oc2:
                            odd_d = st.number_input(
                                "Odds Seri (Referensi Pasar)",
                                min_value=1.01,
                                max_value=50.0,
                                value=float(odds_info["D"]),
                                step=0.05,
                                format="%.2f",
                                key=f"odd_d_{home_team}_{away_team}",
                            )
                        with oc3:
                            odd_a = st.number_input(
                                f"{away_team} Menang (Tamu)",
                                min_value=1.01,
                                max_value=50.0,
                                value=float(odds_info["A"]),
                                step=0.05,
                                format="%.2f",
                                key=f"odd_a_{home_team}_{away_team}",
                            )
                        source_note = "Mode simulasi manual aktif (angka disesuaikan pengguna)"
                        pill_style = "color:#FDE68A;background:rgba(245,158,11,0.14);border:1px solid rgba(251,191,36,0.32);"

                    if odd_h is None or odd_d is None or odd_a is None or min(odd_h, odd_d, odd_a) <= 1.0:
                        st.warning("Input peluang pasar (odds) tidak boleh kosong dan harus berupa angka lebih besar dari 1,00.")
                        st.stop()

                    odds_input = {"H": odd_h, "D": odd_d, "A": odd_a}
                    inv_sum = (1 / odd_h) + (1 / odd_d) + (1 / odd_a)
                    mkt_h = (1 / odd_h) / inv_sum * 100
                    mkt_d = (1 / odd_d) / inv_sum * 100
                    mkt_a = (1 / odd_a) / inv_sum * 100

                    render_html(
                        f"""
                        <div style="background:#1E293B;border:1px solid #334155;border-radius:12px;padding:0.85rem 1rem;margin-top:0.35rem;">
                            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.65rem;">
                                <span style="font-size:0.73rem;font-weight:700;color:#94A3B8;text-transform:uppercase;letter-spacing:0.04em;">
                                    Data Peluang Pasar yang Digunakan
                                </span>
                                <span style="font-size:0.73rem;{pill_style}padding:0.15rem 0.55rem;border-radius:9999px;">
                                    {source_note}
                                </span>
                            </div>
                            <div class="odds-grid">
                                <div class="odds-item">
                                    <div>
                                        <div style="font-size:0.75rem;color:#94A3B8;font-weight:600;">{home_team} Menang</div>
                                        <div style="font-size:0.72rem;color:#64748B;">Peluang pasar {fmt_id(mkt_h, 1)}%</div>
                                    </div>
                                    <div style="font-size:1.1rem;font-weight:800;color:{preview_h_color};margin-top:2px;">{fmt_id(odd_h, 2)}</div>
                                </div>
                                <div class="odds-item">
                                    <div>
                                        <div style="font-size:0.75rem;color:#94A3B8;font-weight:600;">Odds Seri (Input Pasar)</div>
                                        <div style="font-size:0.72rem;color:#64748B;">Peluang pasar {fmt_id(mkt_d, 1)}%</div>
                                    </div>
                                    <div style="font-size:1.1rem;font-weight:800;color:#E2E8F0;margin-top:2px;">{fmt_id(odd_d, 2)}</div>
                                </div>
                                <div class="odds-item">
                                    <div>
                                        <div style="font-size:0.75rem;color:#94A3B8;font-weight:600;">{away_team} Menang</div>
                                        <div style="font-size:0.72rem;color:#64748B;">Peluang pasar {fmt_id(mkt_a, 1)}%</div>
                                    </div>
                                    <div style="font-size:1.1rem;font-weight:800;color:{preview_a_color};margin-top:2px;">{fmt_id(odd_a, 2)}</div>
                                </div>
                            </div>
                        </div>
                        """
                    )

            with tab_cond:
                st.caption(
                    "Coba skenario **\"Bagaimana Jika\"** — misalnya saat pemain inti cedera, ketajaman lini depan meningkat, "
                    "atau ingin menguji perubahan performa 5 laga terakhir."
                )
                use_override = st.toggle(
                    "Ubah statistik performa kedua tim secara manual",
                    value=False,
                    help="Geser angka di bawah untuk melihat bagaimana perubahan performa memengaruhi hasil prediksi.",
                )
                if use_override:
                    col_oh, col_oa = st.columns(2)
                    with col_oh:
                        st.markdown(f"**{home_team} (Tuan Rumah)**")
                        h_elo = st.slider(
                            "Rating Kekuatan Tim / Elo (Kandang)",
                            1250.0,
                            1900.0,
                            float(h_default["elo"]),
                            step=5.0,
                            help="Ukuran kekuatan klub secara keseluruhan (rata-rata liga sekitar 1500). Semakin tinggi berarti tim semakin kuat.",
                            key=f"elo_h_{home_team}",
                        )
                        h_pts = st.slider(
                            "Rata-rata Poin 5 Laga (Kandang)",
                            0.0,
                            3.0,
                            float(h_default["roll5_pts"]),
                            step=0.2,
                            help="0,0 = selalu kalah, 3,0 = selalu menang dalam 5 pertandingan terakhir.",
                            key=f"pts_h_{home_team}",
                        )
                        h_gf = st.slider(
                            "Rata-rata Cetak Gol / Laga (Kandang)",
                            0.0,
                            4.5,
                            float(h_default["roll5_gf"]),
                            step=0.2,
                            help="Rata-rata gol yang berhasil dicetak per pertandingan dalam 5 laga terakhir.",
                            key=f"gf_h_{home_team}",
                        )
                        h_ga = st.slider(
                            "Rata-rata Kebobolan / Laga (Kandang)",
                            0.0,
                            4.5,
                            float(h_default["roll5_ga"]),
                            step=0.2,
                            help="Rata-rata kemasukan gol per laga. Semakin kecil angkanya, pertahanan semakin rapat.",
                            key=f"ga_h_{home_team}",
                        )
                        h_sot = st.slider(
                            "Tembakan Tepat Sasaran / Laga (Kandang)",
                            0.0,
                            12.0,
                            float(h_default["roll5_sot"]),
                            step=0.2,
                            help="Rata-rata tendangan yang mengarah tepat ke gawang lawan (Shots on Target) per laga.",
                            key=f"sot_h_{home_team}",
                        )

                    with col_oa:
                        st.markdown(f"**{away_team} (Tim Tamu)**")
                        a_elo = st.slider(
                            "Rating Kekuatan Tim / Elo (Tamu)",
                            1250.0,
                            1900.0,
                            float(a_default["elo"]),
                            step=5.0,
                            help="Ukuran kekuatan klub secara keseluruhan (rata-rata liga sekitar 1500). Semakin tinggi berarti tim semakin kuat.",
                            key=f"elo_a_{away_team}",
                        )
                        a_pts = st.slider(
                            "Rata-rata Poin 5 Laga (Tamu)",
                            0.0,
                            3.0,
                            float(a_default["roll5_pts"]),
                            step=0.2,
                            help="0,0 = selalu kalah, 3,0 = selalu menang dalam 5 pertandingan terakhir.",
                            key=f"pts_a_{away_team}",
                        )
                        a_gf = st.slider(
                            "Rata-rata Cetak Gol / Laga (Tamu)",
                            0.0,
                            4.5,
                            float(a_default["roll5_gf"]),
                            step=0.2,
                            help="Rata-rata gol yang berhasil dicetak per pertandingan dalam 5 laga terakhir.",
                            key=f"gf_a_{away_team}",
                        )
                        a_ga = st.slider(
                            "Rata-rata Kebobolan / Laga (Tamu)",
                            0.0,
                            4.5,
                            float(a_default["roll5_ga"]),
                            step=0.2,
                            help="Rata-rata kemasukan gol per laga. Semakin kecil angkanya, pertahanan semakin rapat.",
                            key=f"ga_a_{away_team}",
                        )
                        a_sot = st.slider(
                            "Tembakan Tepat Sasaran / Laga (Tamu)",
                            0.0,
                            12.0,
                            float(a_default["roll5_sot"]),
                            step=0.2,
                            help="Rata-rata tendangan yang mengarah tepat ke gawang lawan (Shots on Target) per laga.",
                            key=f"sot_a_{away_team}",
                        )

                    h_str = round(
                        min(99.0, max(45.0, float(h_default["strength_score"]) + (h_elo - float(h_default["elo"])) / 10.0)),
                        1,
                    )
                    a_str = round(
                        min(99.0, max(45.0, float(a_default["strength_score"]) + (a_elo - float(a_default["elo"])) / 10.0)),
                        1,
                    )

                    overrides_input = {
                        "home": {
                            "elo": h_elo,
                            "strength_score": h_str,
                            "roll5_pts": h_pts,
                            "roll5_gf": h_gf,
                            "roll5_ga": h_ga,
                            "roll5_sot": h_sot,
                        },
                        "away": {
                            "elo": a_elo,
                            "strength_score": a_str,
                            "roll5_pts": a_pts,
                            "roll5_gf": a_gf,
                            "roll5_ga": a_ga,
                            "roll5_sot": a_sot,
                        },
                    }

    with status_col:
        status_parts = []
        if odds_input is not None:
            status_parts.append("Peluang pasar aktif")
        if overrides_input is not None:
            status_parts.append("Simulasi kondisi tim aktif")
        status_label = (
            " · ".join(status_parts)
            if status_parts
            else f"Basis data: {snapshot_prefix} ({latest_date_label})"
        )
        render_html(f'<div class="status-note">{status_label}</div>')


# ---------------------------------------------------------------------------
# Validasi & Inferensi Model
# ---------------------------------------------------------------------------
if home_team == away_team:
    st.warning("Tim tuan rumah dan tim tamu tidak boleh sama. Silakan pilih dua tim yang berbeda.")
    st.stop()

result = predict_match(
    home_team=home_team,
    away_team=away_team,
    odds=odds_input,
    overrides=overrides_input,
)

probs = result["probabilities"]
pct_h = round(probs["H"] * 100)
pct_a = 100 - pct_h

lam_h = result["expected_goals"]["lambda_home"]
lam_a = result["expected_goals"]["lambda_away"]
over_2_5_pct = round(result["over_2_5_prob"] * 100)
btts_pct = round(result["btts_prob"] * 100)
top_scores_html = "".join(
    f'<span class="score-chip">{s["score"]} <span style="color:#94A3B8;font-weight:600;">({s["prob"]*100:.1f}%)</span></span>'
    for s in result["top_scores"]
)

if over_2_5_pct >= 55:
    goal_label, goal_color = "Cenderung Banyak Gol", "#34D399"
elif over_2_5_pct >= 45:
    goal_label, goal_color = "Jumlah Gol Seimbang", "#CBD5E1"
else:
    goal_label, goal_color = "Cenderung Sedikit Gol", "#60A5FA"

if btts_pct >= 55:
    btts_label, btts_color = "Kemungkinan Besar Ya", "#60A5FA"
elif btts_pct >= 45:
    btts_label, btts_color = "Peluang Berimbang", "#CBD5E1"
else:
    btts_label, btts_color = "Cenderung Tidak", "#94A3B8"

home_color, away_color = resolve_match_colors(home_team, away_team)
home_badge_bg = _hex_to_rgba(home_color, 0.16)
away_badge_bg = _hex_to_rgba(away_color, 0.16)

narrative = build_narrative(
    result,
    odds_used=(odds_input is not None),
    home_color=home_color,
    away_color=away_color,
)


# ---------------------------------------------------------------------------
# Kartu 2: HASIL PREDIKSI UTAMA
# ---------------------------------------------------------------------------
mode_pill = (
    '<span style="display:inline-flex;align-items:center;padding:0.18rem 0.6rem;border-radius:9999px;'
    'background:rgba(139, 92, 246, 0.18);color:#DDD6FE;font-size:0.72rem;font-weight:700;">+ Data Peluang Pasar</span>'
    if result["mode"] == "with_odds"
    else ""
)

render_html(
    f"""
    <div class="epl-card">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
            <div style="display:flex;align-items:center;gap:0.65rem;flex-wrap:wrap;">
                <span style="font-size:0.72rem;font-weight:700;letter-spacing:0.06em;color:#64748B;text-transform:uppercase;">
                    HASIL PREDIKSI UTAMA
                </span>
                <span style="display:inline-flex;align-items:center;gap:0.38rem;padding:0.2rem 0.68rem;border-radius:9999px;
                             background:{narrative['badge_bg']};color:{narrative['badge_fg']};font-size:0.74rem;font-weight:700;">
                    <span style="width:6px;height:6px;border-radius:9999px;background:{narrative['badge_dot']};"></span>
                    {narrative['badge_text']}
                </span>
                {mode_pill}
            </div>
            <div style="display:inline-flex;align-items:center;gap:0.45rem;font-size:0.84rem;font-weight:700;color:#94A3B8;">
                {team_badge_html(home_team, size=22)}
                <span>{home_team} vs {away_team}</span>
                {team_badge_html(away_team, size=22)}
            </div>
        </div>
        <div class="pred-headline">
            {narrative['headline']}
        </div>
        <div style="display:flex;width:100%;height:14px;border-radius:9999px;overflow:hidden;background:#1E293B;">
            <div style="width:{probs['H']*100:.2f}%;background:{home_color};transition:width 0.3s ease;"></div>
            <div style="width:{probs['A']*100:.2f}%;background:{away_color};transition:width 0.3s ease;"></div>
        </div>
        <div class="prob-legend">
            <div class="prob-legend-item">
                <span class="prob-item-left">
                    <span style="width:9px;height:9px;border-radius:9999px;background:{home_color};flex-shrink:0;"></span>
                    <span>{home_team} Menang (H)</span>
                </span>
                <span class="prob-dash">&mdash;</span>
                <span style="color:{home_color};font-size:0.95rem;">{pct_h}%</span>
            </div>
            <div class="prob-legend-item">
                <span class="prob-item-left">
                    <span style="width:9px;height:9px;border-radius:9999px;background:{away_color};flex-shrink:0;"></span>
                    <span>{away_team} Menang (A)</span>
                </span>
                <span class="prob-dash">&mdash;</span>
                <span style="color:{away_color};font-size:0.95rem;">{pct_a}%</span>
            </div>
        </div>
        <div class="cond-note">
            <strong>Catatan Model 2 Kelas (Tanpa Seri):</strong> Probabilitas di atas bersifat bersyarat (<em>P(H) + P(A) = 100%</em>) jika pertandingan tidak berakhir seri.
        </div>
        <div class="kpi-grid">
            <div class="kpi-box">
                <div class="kpi-top">
                    <span class="kpi-label">Perkiraan Jumlah Gol</span>
                </div>
                <div class="kpi-value">{goal_label}</div>
                <div class="kpi-sub">
                    Peluang &gt; 2 gol (Over 2,5): <strong style="color:{goal_color};">{over_2_5_pct}%</strong>
                    <br>Expected Goals (xG): <strong>{fmt_id(lam_h, 2)} &ndash; {fmt_id(lam_a, 2)}</strong>
                </div>
            </div>
            <div class="kpi-box">
                <div class="kpi-top">
                    <span class="kpi-label">Kedua Tim Cetak Gol</span>
                </div>
                <div class="kpi-value">{btts_label}</div>
                <div class="kpi-sub">
                    Peluang kedua tim sama-sama bikin gol (BTTS): <strong style="color:{btts_color};">{btts_pct}%</strong>
                </div>
            </div>
            <div class="kpi-box">
                <div class="kpi-top">
                    <span class="kpi-label">Skor Paling Mungkin (Non-Seri)</span>
                </div>
                <div class="score-chip-row">{top_scores_html}</div>
                <div class="kpi-sub" style="margin-top:0.45rem;">
                    Top 3 kombinasi skor penentu hasil dari distribusi Poisson
                </div>
            </div>
        </div>
    </div>
    """
)


# ---------------------------------------------------------------------------
# Kartu 2B: Rekor Pertemuan (Head-to-Head)
# ---------------------------------------------------------------------------
h2h = get_h2h_stats(home_team, away_team, h2h_index)
h2h_home_bg = _tint_on_slate(home_color, 0.44)
h2h_draw_accent = (
    "#F59E0B"
    if _color_family(home_color) not in ("yellow_gold", "orange")
    and _color_family(away_color) not in ("yellow_gold", "orange")
    else "#94A3B8"
)
h2h_draw_bg = _tint_on_slate(h2h_draw_accent, 0.36)
h2h_away_bg = _tint_on_slate(away_color, 0.44)

if h2h["total"] == 0:
    h2h_segments_html = (
        f'<div style="width:100%;height:100%;display:flex;align-items:center;justify-content:center;'
        f'padding:0 0.5rem;text-align:center;font-size:0.74rem;font-weight:600;color:#64748B;line-height:1.2;">'
        f'Belum pernah bertemu di EPL ({seasons_range_label})</div>'
    )
    h2h_stem_pct = 50.0
    h2h_footer_html = ""
else:
    seg_parts: list[str] = []
    if h2h["home_wins"] > 0:
        lbl_h = f"{h2h['pct_h']}%" if h2h["bar_w_h"] >= 8.0 else ""
        seg_parts.append(
            f'<div class="h2h-seg" style="width:{h2h["bar_w_h"]:.2f}%;background:{h2h_home_bg};">{lbl_h}</div>'
        )
    if h2h["draws"] > 0:
        lbl_d = f"{h2h['pct_d']}%" if h2h["bar_w_d"] >= 8.0 else ""
        seg_parts.append(
            f'<div class="h2h-seg" style="width:{h2h["bar_w_d"]:.2f}%;background:{h2h_draw_bg};">{lbl_d}</div>'
        )
    if h2h["away_wins"] > 0:
        lbl_a = f"{h2h['pct_a']}%" if h2h["bar_w_a"] >= 8.0 else ""
        seg_parts.append(
            f'<div class="h2h-seg" style="width:{h2h["bar_w_a"]:.2f}%;background:{h2h_away_bg};">{lbl_a}</div>'
        )
    h2h_segments_html = "".join(seg_parts)
    h2h_stem_pct = (
        min(74.0, max(26.0, h2h["bar_w_h"] + (h2h["bar_w_d"] / 2.0)))
        if h2h["draws"] > 0
        else 50.0
    )
    lm = h2h["last_match"]
    h2h_footer_html = (
        f'<div class="h2h-footer">'
        f'<span>Pertemuan terakhir ({fmt_date_id(lm["iso_date"])}): '
        f'<strong style="color:#E2E8F0;">{lm["home"]} {lm["hg"]} &ndash; {lm["ag"]} {lm["away"]}</strong></span>'
        f'<span>Agregat gol pertemuan: '
        f'<strong style="color:{home_color};">{home_team} {h2h["home_goals"]}</strong> &ndash; '
        f'<strong style="color:{away_color};">{h2h["away_goals"]} {away_team}</strong></span>'
        f'</div>'
        if lm
        else ""
    )

render_html(
    f"""
    <div class="epl-card">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
            <span style="font-size:0.72rem;font-weight:700;letter-spacing:0.06em;color:#64748B;text-transform:uppercase;">
                REKOR PERTEMUAN (HEAD-TO-HEAD)
            </span>
            <span style="font-size:0.75rem;font-weight:600;color:#94A3B8;">
                Premier League {seasons_range_label}
            </span>
        </div>
        <div class="h2h-wrap">
            <div class="h2h-team-col h2h-home">
                <div class="h2h-logo-box" style="border-color:{_hex_to_rgba(home_color, 0.42)};">
                    {team_badge_html(home_team, size=46)}
                </div>
                <div class="h2h-team-name">{home_team}</div>
                <div class="h2h-team-pct">({h2h['pct_h']}%)</div>
            </div>
            <div class="h2h-total-head">
                <div class="h2h-total-num">{h2h['total']}</div>
                <div class="h2h-total-lbl">Pertemuan</div>
            </div>
            <div class="h2h-team-col h2h-away">
                <div class="h2h-logo-box" style="border-color:{_hex_to_rgba(away_color, 0.42)};">
                    {team_badge_html(away_team, size=46)}
                </div>
                <div class="h2h-team-name">{away_team}</div>
                <div class="h2h-team-pct">({h2h['pct_a']}%)</div>
            </div>
            <div class="h2h-bar-block">
                <div class="h2h-bar-row">
                    <div class="h2h-conn left"></div>
                    <div class="h2h-bar-track">
                        {h2h_segments_html}
                    </div>
                    <div class="h2h-conn right"></div>
                </div>
                <div class="h2h-under-bar">
                    <div class="h2h-wins-row">
                        <span><strong style="color:{home_color};">{h2h['home_wins']}</strong> Menang</span>
                        <span><strong style="color:{away_color};">{h2h['away_wins']}</strong> Menang</span>
                    </div>
                    <div class="h2h-draw-callout" style="left:{h2h_stem_pct:.2f}%;">
                        <div class="h2h-draw-stem"></div>
                        <div style="font-size:0.84rem;font-weight:700;color:#E2E8F0;white-space:nowrap;line-height:1.2;">
                            {h2h['draws']} Seri
                        </div>
                        <div style="font-size:0.8rem;font-weight:600;color:#94A3B8;margin-top:1px;">
                            ({h2h['pct_d']}%)
                        </div>
                    </div>
                </div>
            </div>
        </div>
        {h2h_footer_html}
    </div>
    """
)


# ---------------------------------------------------------------------------
# Kartu 3: Kenapa Hasil Prediksinya Seperti Ini? & Perbandingan Kondisi Tim
# ---------------------------------------------------------------------------
hc = result["team_comparison"]["home"]
ac = result["team_comparison"]["away"]

gf_home_style = f"color:{home_color};" if hc["roll5_gf"] > ac["roll5_gf"] else ""
gf_away_style = f"color:{away_color};" if ac["roll5_gf"] > hc["roll5_gf"] else ""

ga_home_style = f"color:{home_color};" if hc["roll5_ga"] < ac["roll5_ga"] else ""
ga_away_style = f"color:{away_color};" if ac["roll5_ga"] < hc["roll5_ga"] else ""

xg_home_style = f"color:{home_color};" if lam_h > lam_a else ""
xg_away_style = f"color:{away_color};" if lam_a > lam_h else ""

str_h = min(100.0, max(0.0, float(hc["strength_score"])))
str_a = min(100.0, max(0.0, float(ac["strength_score"])))

render_html(
    f"""
    <div class="epl-card">
        <div style="font-size:1.05rem;font-weight:800;color:#F8FAFC;letter-spacing:-0.015em;">
            Kenapa Hasil Prediksinya Seperti Ini?
        </div>
        <div style="font-size:0.86rem;color:#CBD5E1;margin-top:0.35rem;line-height:1.55;">
            {narrative['summary']}
        </div>
        <div class="reason-grid">
            <div class="reason-box">
                <div class="reason-head">
                    <span class="reason-title">Faktor Kandang &amp; Kekuatan Tim</span>
                </div>
                <div class="reason-text">{narrative['card1']}</div>
            </div>
            <div class="reason-box">
                <div class="reason-head">
                    <span class="reason-title">Tren 5 Laga Terakhir</span>
                </div>
                <div class="reason-text">{narrative['card2']}</div>
            </div>
            <div class="reason-box">
                <div class="reason-head">
                    <span class="reason-title">Adu Serangan vs Pertahanan</span>
                </div>
                <div class="reason-text">{narrative['card3']}</div>
            </div>
        </div>
        <hr style="margin:1.5rem 0 1rem 0;border:none;border-top:1px solid #1E293B;">
        <div class="comp-row header-row">
            <div class="comp-left">
                {team_badge_html(home_team, size=34)}
                <div class="comp-team-meta">
                    <span class="comp-team-name">{home_team}</span>
                    <span class="comp-role-pill" style="background:{home_badge_bg};color:{home_color};">
                        Tuan Rumah
                    </span>
                </div>
            </div>
            <div class="comp-center">
                <span style="font-size:0.72rem;font-weight:700;letter-spacing:0.06em;color:#64748B;text-transform:uppercase;">
                    PERBANDINGAN KONDISI TIM
                </span>
            </div>
            <div class="comp-right">
                <div class="comp-team-meta right">
                    <span class="comp-team-name">{away_team}</span>
                    <span class="comp-role-pill" style="background:{away_badge_bg};color:{away_color};">
                        Tim Tamu
                    </span>
                </div>
                {team_badge_html(away_team, size=34)}
            </div>
        </div>
        <div class="comp-row">
            <div class="comp-left">
                {last5_badges_html(hc['last5_results'])}
            </div>
            <div class="comp-center">
                <div class="comp-metric-title">Performa 5 Laga Terakhir</div>
                <div class="comp-metric-sub">M = Menang &middot; S = Seri &middot; K = Kalah</div>
            </div>
            <div class="comp-right">
                {last5_badges_html(ac['last5_results'])}
            </div>
        </div>
        <div class="comp-row">
            <div class="comp-left">
                <span class="comp-val" style="{gf_home_style}">{fmt_id(hc['roll5_gf'], 1)} gol/laga</span>
            </div>
            <div class="comp-center">
                <div class="comp-metric-title">Rata-rata Cetak Gol</div>
                <div class="comp-metric-sub">Produktivitas gol dalam 5 pertandingan terakhir</div>
            </div>
            <div class="comp-right">
                <span class="comp-val" style="{gf_away_style}">{fmt_id(ac['roll5_gf'], 1)} gol/laga</span>
            </div>
        </div>
        <div class="comp-row">
            <div class="comp-left">
                <span class="comp-val" style="{ga_home_style}">{fmt_id(hc['roll5_ga'], 1)} gol/laga</span>
            </div>
            <div class="comp-center">
                <div class="comp-metric-title">Rata-rata Kebobolan</div>
                <div class="comp-metric-sub">Semakin kecil angkanya, pertahanan semakin rapat</div>
            </div>
            <div class="comp-right">
                <span class="comp-val" style="{ga_away_style}">{fmt_id(ac['roll5_ga'], 1)} gol/laga</span>
            </div>
        </div>
        <div class="comp-row">
            <div class="comp-left">
                <span class="comp-val" style="{xg_home_style}">{fmt_id(lam_h, 2)} xG</span>
            </div>
            <div class="comp-center">
                <div class="comp-metric-title">Expected Goals (xG) Laga Ini</div>
                <div class="comp-metric-sub">Perkiraan rata-rata gol dari Model Dual Poisson</div>
            </div>
            <div class="comp-right">
                <span class="comp-val" style="{xg_away_style}">{fmt_id(lam_a, 2)} xG</span>
            </div>
        </div>
        <div class="comp-row">
            <div class="comp-left strength-side">
                <span class="comp-val" style="color:{home_color};">{round(str_h)} / 100</span>
                <div class="strength-bar-wrap">
                    <div style="width:{str_h:.1f}%;height:100%;background:{home_color};border-radius:9999px;"></div>
                </div>
            </div>
            <div class="comp-center">
                <div class="comp-metric-title">Tingkat Kekuatan Tim</div>
                <div class="comp-metric-sub">Skor kekuatan dari data terakhir klub di EPL (skala 100)</div>
            </div>
            <div class="comp-right strength-side">
                <div class="strength-bar-wrap" style="display:flex;justify-content:flex-end;">
                    <div style="width:{str_a:.1f}%;height:100%;background:{away_color};border-radius:9999px;"></div>
                </div>
                <span class="comp-val" style="color:{away_color};">{round(str_a)} / 100</span>
            </div>
        </div>
    </div>
    <div style="text-align:center;font-size:0.75rem;color:#64748B;margin-top:0.35rem;">
        Prediksi biner (H vs A tanpa seri) dihitung menggunakan Model Dual Poisson (data latih non-seri {trained_seasons_label}, snapshot performa terakhir per {latest_date_label}). Untuk analisis &amp; edukasi, bukan jaminan hasil atau saran taruhan.
    </div>
    """
)
