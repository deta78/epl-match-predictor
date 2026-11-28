"""
Prediksi Pertandingan Liga Inggris — Aplikasi Web Streamlit
===========================================================
Menggunakan modul inferensi `predict.py` dan artefak model Dual Poisson
(`artifacts/poisson_no_odds.joblib`, `artifacts/poisson_with_odds.joblib`,
dan `artifacts/teams_state.json`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from predict import predict_match

# ---------------------------------------------------------------------------
# Konfigurasi Halaman
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Prediksi Pertandingan Liga Inggris",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
TEAMS_STATE_PATH = BASE_DIR / "artifacts" / "teams_state.json"

# Kode 3 huruf & warna identitas klub EPL
TEAM_META: dict[str, tuple[str, str, str]] = {
    # Nama Tim: (Kode, Warna Latar, Warna Teks)
    "Arsenal": ("ARS", "#EF0107", "#FFFFFF"),
    "Aston Villa": ("AVL", "#670E36", "#FFFFFF"),
    "Bournemouth": ("BOU", "#DA291C", "#FFFFFF"),
    "Brentford": ("BRE", "#E30613", "#FFFFFF"),
    "Brighton": ("BHA", "#0057B8", "#FFFFFF"),
    "Burnley": ("BUR", "#6C1D45", "#FFFFFF"),
    "Cardiff": ("CAR", "#0070B5", "#FFFFFF"),
    "Chelsea": ("CHE", "#034694", "#FFFFFF"),
    "Crystal Palace": ("CRY", "#1B458F", "#FFFFFF"),
    "Everton": ("EVE", "#003399", "#FFFFFF"),
    "Fulham": ("FUL", "#111827", "#FFFFFF"),
    "Huddersfield": ("HUD", "#0E63AD", "#FFFFFF"),
    "Ipswich": ("IPS", "#0044A9", "#FFFFFF"),
    "Leeds": ("LEE", "#1D428A", "#FFFFFF"),
    "Leicester": ("LEI", "#003090", "#FFFFFF"),
    "Liverpool": ("LIV", "#8B1A1A", "#FFFFFF"),
    "Luton": ("LUT", "#F78F1E", "#FFFFFF"),
    "Man City": ("MCI", "#6CABDD", "#0F172A"),
    "Man United": ("MUN", "#DA291C", "#FFFFFF"),
    "Newcastle": ("NEW", "#241F20", "#FFFFFF"),
    "Norwich": ("NOR", "#00A650", "#FFFFFF"),
    "Nott'm Forest": ("NFO", "#DD0000", "#FFFFFF"),
    "Sheffield United": ("SHU", "#EE2737", "#FFFFFF"),
    "Southampton": ("SOU", "#D71920", "#FFFFFF"),
    "Tottenham": ("TOT", "#132257", "#FFFFFF"),
    "Watford": ("WAT", "#FBEE23", "#0F172A"),
    "West Brom": ("WBA", "#122F67", "#FFFFFF"),
    "West Ham": ("WHU", "#7A263A", "#FFFFFF"),
    "Wolves": ("WOL", "#FDB913", "#0F172A"),
}


@st.cache_data
def load_teams_state() -> dict[str, Any]:
    with open(TEAMS_STATE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def fmt_id(val: float, decimals: int = 1) -> str:
    """Format angka desimal dengan koma (gaya Indonesia)."""
    return f"{val:.{decimals}f}".replace(".", ",")


def team_badge_html(team: str, size: int = 28) -> str:
    code, bg, fg = TEAM_META.get(team, (team[:3].upper(), "#37003C", "#FFFFFF"))
    font_size = max(9, int(size * 0.34))
    return (
        f'<span style="display:inline-flex;align-items:center;justify-content:center;'
        f'width:{size}px;height:{size}px;border-radius:9999px;background:{bg};color:{fg};'
        f'font-size:{font_size}px;font-weight:800;letter-spacing:-0.02em;flex-shrink:0;'
        f'box-shadow:0 1px 2px rgba(15,23,42,0.12);">{code}</span>'
    )


def last5_badges_html(results: list[str]) -> str:
    color_map = {
        "M": ("#10B981", "#FFFFFF"),
        "S": ("#64748B", "#FFFFFF"),
        "K": ("#EF4444", "#FFFFFF"),
    }
    pills = []
    for r in results:
        bg, fg = color_map.get(r, ("#94A3B8", "#FFFFFF"))
        pills.append(
            f'<span style="display:inline-flex;align-items:center;justify-content:center;'
            f'width:26px;height:26px;border-radius:9999px;background:{bg};color:{fg};'
            f'font-size:11px;font-weight:700;">{r}</span>'
        )
    return '<div style="display:inline-flex;gap:6px;align-items:center;">' + "".join(pills) + "</div>"


def build_narrative(res: dict[str, Any], odds_used: bool) -> dict[str, str]:
    """Menyusun ringkasan dan 3 kartu alasan dinamis dari hasil inferensi model."""
    home = res["match"]["home_team"]
    away = res["match"]["away_team"]
    p_h = res["probabilities"]["H"]
    p_d = res["probabilities"]["D"]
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

    # 1. Headline & badge utama
    margin = p_h - p_a
    if p_h >= p_a and p_h >= p_d and margin >= 0.06:
        badge_text = "Tuan Rumah Lebih Diunggulkan"
        badge_bg, badge_fg, badge_dot = "#ECFDF5", "#047857", "#10B981"
        headline = f"{home} Lebih Diunggulkan Menang"
    elif p_a > p_h and p_a >= p_d and (-margin) >= 0.06:
        badge_text = "Tim Tamu Lebih Diunggulkan"
        badge_bg, badge_fg, badge_dot = "#EFF6FF", "#1D4ED8", "#3B82F6"
        headline = f"{away} Lebih Diunggulkan Menang"
    else:
        badge_text = "Laga Diprediksi Ketat"
        badge_bg, badge_fg, badge_dot = "#F1F5F9", "#334155", "#64748B"
        if p_h >= p_a:
            headline = f"Laga Ketat, {home} Sedikit Lebih Berpeluang"
        else:
            headline = f"Laga Ketat, {away} Sedikit Lebih Berpeluang"

    # 2. Ringkasan paragraf utama
    if margin >= 0.06:
        fav_sentence = (
            f"{home} lebih dijagokan karena bermain di kandang sendiri"
            + (" dengan rating kekuatan tim yang lebih tinggi" if elo_diff > 25 else " meski kekuatan kedua tim relatif berimbang")
            + (" dan tren 5 laga terakhir yang lebih stabil." if hc["roll5_pts"] >= ac["roll5_pts"] else ".")
        )
    elif margin <= -0.06:
        fav_sentence = (
            f"{away} tetap lebih diunggulkan meski bermain tandang karena kualitas kekuatan tim"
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

    odds_note = " Sinyal pasar dari Odds B365 juga ikut diperhitungkan dalam probabilitas akhir." if odds_used else ""
    summary = fav_sentence + goal_sentence + odds_note

    # 3. Kartu Alasan 1: Faktor Kandang & Kekuatan Tim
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

    # 4. Kartu Alasan 2: Tren 5 Laga Terakhir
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

    # 5. Kartu Alasan 3: Adu Serangan vs Pertahanan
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
# Custom CSS — Mengikuti Referensi Desain Desktop (1440x1024)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    .stApp {
        background-color: #F8FAFC;
    }

    /* Rapi & terpusat seperti layout 1440px */
    .block-container {
        max-width: 1180px;
        padding-top: 1.6rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
    }

    /* Sembunyikan chrome bawaan Streamlit agar tampil bersih */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {
        background: transparent;
        height: 0.5rem;
    }

    /* Card container Streamlit */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0 !important;
        border-radius: 16px !important;
        padding: 1.25rem 1.5rem !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        margin-bottom: 1rem;
    }

    /* Selectbox styling */
    div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 12px !important;
        min-height: 46px !important;
        font-weight: 600 !important;
        color: #0F172A !important;
        transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }
    div[data-baseweb="select"] > div:hover {
        border-color: #94A3B8 !important;
    }
    div[data-baseweb="select"] > div:focus-within {
        border-color: #37003C !important;
        box-shadow: 0 0 0 2px rgba(55, 0, 60, 0.12) !important;
    }

    /* Tombol Utama (Lihat Prediksi) */
    button[kind="primary"] {
        background-color: #37003C !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 12px !important;
        height: 46px !important;
        font-weight: 700 !important;
        font-size: 0.92rem !important;
        letter-spacing: -0.01em;
        transition: background-color 0.15s ease, transform 0.1s ease;
    }
    button[kind="primary"]:hover {
        background-color: #4D0054 !important;
    }

    /* Tombol Sekunder (Swap & Reset) */
    button[kind="secondary"] {
        background-color: #F8FAFC !important;
        color: #334155 !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 12px !important;
        height: 46px !important;
        font-weight: 600 !important;
    }
    button[kind="secondary"]:hover {
        background-color: #F1F5F9 !important;
        border-color: #94A3B8 !important;
        color: #0F172A !important;
    }

    /* Expander Opsional */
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
        color: #334155 !important;
    }
    div[data-testid="stExpander"] summary:hover {
        color: #37003C !important;
    }

    /* Custom HTML Cards */
    .epl-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.5rem 1.75rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        margin-bottom: 1.15rem;
    }

    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 1rem;
        margin-top: 1.25rem;
    }
    .kpi-box {
        border-radius: 12px;
        padding: 1.1rem 1.2rem;
        border: 1px solid #E2E8F0;
        background: #F8FAFC;
        position: relative;
    }
    .kpi-box.featured {
        background: #FAF5FF;
        border-color: #E9D5FF;
    }
    .kpi-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.45rem;
    }
    .kpi-label {
        font-size: 0.8rem;
        font-weight: 600;
        color: #64748B;
    }
    .kpi-box.featured .kpi-label {
        color: #581C87;
    }
    .kpi-icon {
        width: 26px;
        height: 26px;
        border-radius: 8px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 13px;
        font-weight: 700;
    }
    .kpi-value {
        font-size: 1.18rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.25;
        margin-bottom: 0.35rem;
    }
    .kpi-value.score-big {
        font-size: 1.85rem;
        color: #37003C;
        letter-spacing: 0.02em;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #64748B;
        line-height: 1.4;
    }

    .reason-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 1rem;
        margin-top: 1.1rem;
    }
    .reason-box {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.15rem;
    }
    .reason-head {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        margin-bottom: 0.55rem;
    }
    .reason-icon {
        width: 28px;
        height: 28px;
        border-radius: 8px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 14px;
        flex-shrink: 0;
    }
    .reason-title {
        font-size: 0.85rem;
        font-weight: 700;
        color: #0F172A;
    }
    .reason-text {
        font-size: 0.8rem;
        color: #475569;
        line-height: 1.5;
    }

    /* Tabel Perbandingan Kondisi Tim */
    .comp-row {
        display: grid;
        grid-template-columns: 1fr 1.35fr 1fr;
        align-items: center;
        padding: 0.9rem 0;
        border-top: 1px solid #F1F5F9;
        gap: 0.75rem;
    }
    .comp-row.header-row {
        border-top: none;
        padding-top: 0.25rem;
        padding-bottom: 0.9rem;
    }
    .comp-left {
        display: flex;
        align-items: center;
        justify-content: flex-start;
        gap: 0.6rem;
    }
    .comp-center {
        text-align: center;
    }
    .comp-right {
        display: flex;
        align-items: center;
        justify-content: flex-end;
        gap: 0.6rem;
    }
    .comp-metric-title {
        font-size: 0.84rem;
        font-weight: 700;
        color: #0F172A;
    }
    .comp-metric-sub {
        font-size: 0.73rem;
        color: #94A3B8;
        margin-top: 2px;
    }
    .comp-val {
        font-size: 0.96rem;
        font-weight: 800;
        color: #0F172A;
    }
    .comp-val.home-win { color: #059669; }
    .comp-val.away-win { color: #2563EB; }

    .strength-bar-wrap {
        width: 120px;
        height: 7px;
        background: #E2E8F0;
        border-radius: 9999px;
        overflow: hidden;
    }

    @media (max-width: 900px) {
        .kpi-grid, .reason-grid {
            grid-template-columns: 1fr;
        }
        .comp-row {
            grid-template-columns: 1fr;
            text-align: center;
        }
        .comp-left, .comp-right {
            justify-content: center;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Load Data Tim & State Awal
# ---------------------------------------------------------------------------
teams_state = load_teams_state()
active_teams = sorted([t for t, info in teams_state.items() if info.get("active_2425")])
all_teams = sorted(teams_state.keys())

if "home_team" not in st.session_state:
    st.session_state.home_team = "Arsenal" if "Arsenal" in active_teams else active_teams[0]
if "away_team" not in st.session_state:
    st.session_state.away_team = "Liverpool" if "Liverpool" in active_teams else active_teams[1]
if "include_historical" not in st.session_state:
    st.session_state.include_historical = False


def swap_teams() -> None:
    st.session_state.home_team, st.session_state.away_team = (
        st.session_state.away_team,
        st.session_state.home_team,
    )


# ---------------------------------------------------------------------------
# Header Atas
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:0.75rem;margin-bottom:1.15rem;">
        <div>
            <div style="font-size:1.75rem;font-weight:800;color:#37003C;letter-spacing:-0.025em;line-height:1.15;">
                Prediksi Pertandingan Liga Inggris
            </div>
            <div style="font-size:0.88rem;color:#64748B;margin-top:0.25rem;">
                Cek peluang menang, perkiraan skor, dan alasannya secara cepat sebelum laga dimulai.
            </div>
        </div>
        <div style="display:inline-flex;align-items:center;gap:0.45rem;background:#F3E8F6;color:#37003C;
                    padding:0.42rem 0.9rem;border-radius:9999px;font-size:0.78rem;font-weight:700;
                    border:1px solid #E9D5FF;">
            <span style="width:7px;height:7px;border-radius:9999px;background:#37003C;display:inline-block;"></span>
            Premier League &middot; Analisis Pra-Pertandingan
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Kartu 1: Pemilihan Tim & Panel Opsional (Kondisi Tim / Odds)
# ---------------------------------------------------------------------------
team_options = all_teams if st.session_state.include_historical else active_teams
if st.session_state.home_team not in team_options:
    st.session_state.home_team = team_options[0]
if st.session_state.away_team not in team_options:
    st.session_state.away_team = team_options[1] if len(team_options) > 1 else team_options[0]

with st.container(border=True):
    c_home, c_swap, c_away, c_btn = st.columns([4.15, 0.65, 4.15, 1.85], gap="small")

    with c_home:
        h_badge = team_badge_html(st.session_state.home_team, size=20)
        st.markdown(
            f"""
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.3rem;">
                <span style="display:inline-flex;align-items:center;gap:6px;font-size:0.8rem;font-weight:600;color:#475569;">
                    {h_badge} Tuan Rumah (Kandang)
                </span>
                <span style="font-size:0.76rem;font-weight:700;color:#059669;">Main di Kandang</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.selectbox(
            "Tuan Rumah",
            options=team_options,
            key="home_team",
            label_visibility="collapsed",
        )

    with c_swap:
        st.markdown('<div style="height:26px;"></div>', unsafe_allow_html=True)
        st.button(
            "⇄",
            on_click=swap_teams,
            help="Tukar tim tuan rumah dan tim tamu",
            use_container_width=True,
        )

    with c_away:
        a_badge = team_badge_html(st.session_state.away_team, size=20)
        st.markdown(
            f"""
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.3rem;">
                <span style="display:inline-flex;align-items:center;gap:6px;font-size:0.8rem;font-weight:600;color:#475569;">
                    {a_badge} Tim Tamu (Tandang)
                </span>
                <span style="font-size:0.76rem;font-weight:700;color:#2563EB;">Main Tandang</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.selectbox(
            "Tim Tamu",
            options=team_options,
            key="away_team",
            label_visibility="collapsed",
        )

    with c_btn:
        st.markdown('<div style="height:26px;"></div>', unsafe_allow_html=True)
        st.button("Lihat Prediksi", type="primary", use_container_width=True)

    st.markdown(
        '<hr style="margin:0.85rem 0 0.55rem 0;border:none;border-top:1px solid #F1F5F9;">',
        unsafe_allow_html=True,
    )

    home_team = st.session_state.home_team
    away_team = st.session_state.away_team
    h_default = teams_state[home_team]
    a_default = teams_state[away_team]

    odds_input: dict[str, float] | None = None
    overrides_input: dict[str, Any] | None = None

    exp_col, status_col = st.columns([3.2, 1.8])
    with exp_col:
        with st.expander("Sesuaikan Kondisi Tim / Odds (Opsional)", expanded=False):
            tab_odds, tab_cond, tab_scope = st.tabs(
                ["Odds Pasar (B365)", "Sesuaikan Kondisi Tim", "Filter Tim"]
            )

            with tab_odds:
                use_odds = st.toggle(
                    "Aktifkan Mode Odds Bet365 (Model 12 Fitur)",
                    value=False,
                    help="Masukkan odds desimal (> 1.00) untuk menggabungkan sinyal pasar ke dalam Model Poisson.",
                )
                if use_odds:
                    oc1, oc2, oc3 = st.columns(3)
                    with oc1:
                        odd_h = st.number_input(
                            f"Odds {home_team} (H)",
                            min_value=1.01,
                            max_value=50.0,
                            value=2.30,
                            step=0.05,
                            format="%.2f",
                        )
                    with oc2:
                        odd_d = st.number_input(
                            "Odds Seri (D)",
                            min_value=1.01,
                            max_value=50.0,
                            value=3.40,
                            step=0.05,
                            format="%.2f",
                        )
                    with oc3:
                        odd_a = st.number_input(
                            f"Odds {away_team} (A)",
                            min_value=1.01,
                            max_value=50.0,
                            value=3.10,
                            step=0.05,
                            format="%.2f",
                        )
                    odds_input = {"H": odd_h, "D": odd_d, "A": odd_a}
                    inv_sum = (1 / odd_h) + (1 / odd_d) + (1 / odd_a)
                    st.caption(
                        f"Implied probability pasar (overround dihapus): "
                        f"H {(1/odd_h)/inv_sum*100:.1f}% · D {(1/odd_d)/inv_sum*100:.1f}% · A {(1/odd_a)/inv_sum*100:.1f}%"
                    )

            with tab_cond:
                use_override = st.toggle(
                    "Ubah statistik performa 5 laga & Elo secara manual",
                    value=False,
                    help="Berguna untuk simulasi skenario (mis. pemain kunci cedera atau tren performa berubah).",
                )
                if use_override:
                    col_oh, col_oa = st.columns(2)
                    with col_oh:
                        st.markdown(f"**{home_team} (Tuan Rumah)**")
                        h_elo = st.slider(
                            "Elo Rating (Home)",
                            1250.0,
                            1900.0,
                            float(h_default["elo"]),
                            step=5.0,
                            key=f"elo_h_{home_team}",
                        )
                        h_pts = st.slider(
                            "Rata-rata Poin 5 Laga (Home)",
                            0.0,
                            3.0,
                            float(h_default["roll5_pts"]),
                            step=0.2,
                            key=f"pts_h_{home_team}",
                        )
                        h_gf = st.slider(
                            "Rata-rata Cetak Gol (Home)",
                            0.0,
                            4.5,
                            float(h_default["roll5_gf"]),
                            step=0.2,
                            key=f"gf_h_{home_team}",
                        )
                        h_ga = st.slider(
                            "Rata-rata Kebobolan (Home)",
                            0.0,
                            4.5,
                            float(h_default["roll5_ga"]),
                            step=0.2,
                            key=f"ga_h_{home_team}",
                        )
                        h_sot = st.slider(
                            "Shots on Target / Laga (Home)",
                            0.0,
                            12.0,
                            float(h_default["roll5_sot"]),
                            step=0.2,
                            key=f"sot_h_{home_team}",
                        )

                    with col_oa:
                        st.markdown(f"**{away_team} (Tim Tamu)**")
                        a_elo = st.slider(
                            "Elo Rating (Away)",
                            1250.0,
                            1900.0,
                            float(a_default["elo"]),
                            step=5.0,
                            key=f"elo_a_{away_team}",
                        )
                        a_pts = st.slider(
                            "Rata-rata Poin 5 Laga (Away)",
                            0.0,
                            3.0,
                            float(a_default["roll5_pts"]),
                            step=0.2,
                            key=f"pts_a_{away_team}",
                        )
                        a_gf = st.slider(
                            "Rata-rata Cetak Gol (Away)",
                            0.0,
                            4.5,
                            float(a_default["roll5_gf"]),
                            step=0.2,
                            key=f"gf_a_{away_team}",
                        )
                        a_ga = st.slider(
                            "Rata-rata Kebobolan (Away)",
                            0.0,
                            4.5,
                            float(a_default["roll5_ga"]),
                            step=0.2,
                            key=f"ga_a_{away_team}",
                        )
                        a_sot = st.slider(
                            "Shots on Target / Laga (Away)",
                            0.0,
                            12.0,
                            float(a_default["roll5_sot"]),
                            step=0.2,
                            key=f"sot_a_{away_team}",
                        )

                    # Hitung ulang strength_score proporsional terhadap perubahan Elo (skala 50-95)
                    h_str = round(min(99.0, max(45.0, float(h_default["strength_score"]) + (h_elo - float(h_default["elo"])) / 10.0)), 1)
                    a_str = round(min(99.0, max(45.0, float(a_default["strength_score"]) + (a_elo - float(a_default["elo"])) / 10.0)), 1)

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

            with tab_scope:
                st.checkbox(
                    "Tampilkan juga 9 tim historis/degradasi (total 29 tim)",
                    key="include_historical",
                    help="Secara default hanya menampilkan 20 tim aktif EPL musim 2024/25.",
                )

    with status_col:
        status_parts = []
        if odds_input is not None:
            status_parts.append("Mode Odds B365 (12 fitur)")
        if overrides_input is not None:
            status_parts.append("Kondisi tim disesuaikan")
        status_label = " · ".join(status_parts) if status_parts else "Menggunakan data performa otomatis terbaru"
        st.markdown(
            f'<div style="text-align:right;font-size:0.78rem;color:#94A3B8;padding-top:0.35rem;">{status_label}</div>',
            unsafe_allow_html=True,
        )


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
pct_d = round(probs["D"] * 100)
pct_a = 100 - pct_h - pct_d  # Pastikan tampilan persentase bulat selalu berjumlah 100%

lam_h = result["expected_goals"]["lambda_home"]
lam_a = result["expected_goals"]["lambda_away"]
top_scores = result["top_scores"]
over_2_5_pct = round(result["over_2_5_prob"] * 100)
btts_pct = round(result["btts_prob"] * 100)

if over_2_5_pct >= 55:
    goal_label = "Cenderung Banyak Gol"
    goal_color = "#059669"
elif over_2_5_pct >= 45:
    goal_label = "Jumlah Gol Seimbang"
    goal_color = "#475569"
else:
    goal_label = "Cenderung Sedikit Gol"
    goal_color = "#2563EB"

if btts_pct >= 55:
    btts_label = "Kemungkinan Besar Ya"
    btts_color = "#2563EB"
elif btts_pct >= 45:
    btts_label = "Peluang Berimbang"
    btts_color = "#475569"
else:
    btts_label = "Cenderung Tidak"
    btts_color = "#64748B"

narrative = build_narrative(result, odds_used=(odds_input is not None))


# ---------------------------------------------------------------------------
# Kartu 2: HASIL PREDIKSI UTAMA
# ---------------------------------------------------------------------------
s0 = f"{top_scores[0]['home_goals']} – {top_scores[0]['away_goals']}"
s1 = f"{top_scores[1]['home_goals']} - {top_scores[1]['away_goals']}"
s2 = f"{top_scores[2]['home_goals']} - {top_scores[2]['away_goals']}"

mode_pill = (
    '<span style="display:inline-flex;align-items:center;padding:0.18rem 0.6rem;border-radius:9999px;'
    'background:#F3E8F6;color:#37003C;font-size:0.72rem;font-weight:700;">Mode 12 Fitur &middot; Odds B365</span>'
    if result["mode"] == "with_odds"
    else ""
)

st.markdown(
    f"""
    <div class="epl-card">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
            <div style="display:flex;align-items:center;gap:0.65rem;flex-wrap:wrap;">
                <span style="font-size:0.72rem;font-weight:700;letter-spacing:0.06em;color:#94A3B8;text-transform:uppercase;">
                    HASIL PREDIKSI UTAMA
                </span>
                <span style="display:inline-flex;align-items:center;gap:0.38rem;padding:0.2rem 0.68rem;border-radius:9999px;
                             background:{narrative['badge_bg']};color:{narrative['badge_fg']};font-size:0.74rem;font-weight:700;">
                    <span style="width:6px;height:6px;border-radius:9999px;background:{narrative['badge_dot']};"></span>
                    {narrative['badge_text']}
                </span>
                {mode_pill}
            </div>
            <div style="font-size:0.84rem;font-weight:700;color:#475569;">
                {home_team} vs {away_team}
            </div>
        </div>

        <div style="font-size:1.45rem;font-weight:800;color:#0F172A;letter-spacing:-0.02em;margin:0.55rem 0 0.9rem 0;">
            {narrative['headline']}
        </div>

        <!-- Stacked Horizontal Probability Bar -->
        <div style="display:flex;width:100%;height:12px;border-radius:9999px;overflow:hidden;background:#E2E8F0;">
            <div style="width:{probs['H']*100:.2f}%;background:#10B981;"></div>
            <div style="width:{probs['D']*100:.2f}%;background:#64748B;"></div>
            <div style="width:{probs['A']*100:.2f}%;background:#3B82F6;"></div>
        </div>

        <!-- Legend -->
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;
                    margin-top:0.65rem;font-size:0.82rem;font-weight:700;">
            <div style="display:inline-flex;align-items:center;gap:0.45rem;color:#0F172A;">
                <span style="width:8px;height:8px;border-radius:9999px;background:#10B981;"></span>
                {home_team} Menang &mdash; <span style="color:#059669;">{pct_h}%</span>
            </div>
            <div style="display:inline-flex;align-items:center;gap:0.45rem;color:#0F172A;">
                <span style="width:8px;height:8px;border-radius:9999px;background:#64748B;"></span>
                Seri &mdash; <span style="color:#475569;">{pct_d}%</span>
            </div>
            <div style="display:inline-flex;align-items:center;gap:0.45rem;color:#0F172A;">
                <span style="width:8px;height:8px;border-radius:9999px;background:#3B82F6;"></span>
                {away_team} Menang &mdash; <span style="color:#2563EB;">{pct_a}%</span>
            </div>
        </div>

        <!-- 3 KPI Cards -->
        <div class="kpi-grid">
            <div class="kpi-box featured">
                <div class="kpi-top">
                    <span class="kpi-label">Perkiraan Skor Paling Mungkin</span>
                    <span class="kpi-icon" style="background:#F3E8FF;color:#6B21A8;">&#9678;</span>
                </div>
                <div class="kpi-value score-big">{s0}</div>
                <div class="kpi-sub">
                    Alternatif terdekat: <strong>{s1}</strong> dan <strong>{s2}</strong>
                </div>
            </div>

            <div class="kpi-box">
                <div class="kpi-top">
                    <span class="kpi-label">Perkiraan Jumlah Gol</span>
                    <span class="kpi-icon" style="background:#ECFDF5;color:#059669;">&#9889;</span>
                </div>
                <div class="kpi-value">{goal_label}</div>
                <div class="kpi-sub">
                    Peluang tercipta lebih dari 2 gol: <strong style="color:{goal_color};">{over_2_5_pct}%</strong>
                    <br>Expected Goals (xG): <strong>{fmt_id(lam_h, 2)} &ndash; {fmt_id(lam_a, 2)}</strong>
                </div>
            </div>

            <div class="kpi-box">
                <div class="kpi-top">
                    <span class="kpi-label">Kedua Tim Cetak Gol</span>
                    <span class="kpi-icon" style="background:#EFF6FF;color:#2563EB;">&#10003;</span>
                </div>
                <div class="kpi-value">{btts_label}</div>
                <div class="kpi-sub">
                    Peluang kedua tim sama-sama bikin gol: <strong style="color:{btts_color};">{btts_pct}%</strong>
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Kartu 3: Kenapa Hasil Prediksinya Seperti Ini? & Perbandingan Kondisi Tim
# ---------------------------------------------------------------------------
hc = result["team_comparison"]["home"]
ac = result["team_comparison"]["away"]

gf_home_cls = "home-win" if hc["roll5_gf"] > ac["roll5_gf"] else ""
gf_away_cls = "away-win" if ac["roll5_gf"] > hc["roll5_gf"] else ""

ga_home_cls = "home-win" if hc["roll5_ga"] < ac["roll5_ga"] else ""
ga_away_cls = "away-win" if ac["roll5_ga"] < hc["roll5_ga"] else ""

xg_home_cls = "home-win" if lam_h > lam_a else ""
xg_away_cls = "away-win" if lam_a > lam_h else ""

str_h = min(100.0, max(0.0, float(hc["strength_score"])))
str_a = min(100.0, max(0.0, float(ac["strength_score"])))

st.markdown(
    f"""
    <div class="epl-card">
        <div style="font-size:1.05rem;font-weight:800;color:#0F172A;letter-spacing:-0.015em;">
            Kenapa Hasil Prediksinya Seperti Ini?
        </div>
        <div style="font-size:0.86rem;color:#475569;margin-top:0.35rem;line-height:1.55;">
            {narrative['summary']}
        </div>

        <div class="reason-grid">
            <div class="reason-box">
                <div class="reason-head">
                    <span class="reason-icon" style="background:#ECFDF5;color:#059669;">&#8962;</span>
                    <span class="reason-title">Faktor Kandang &amp; Kekuatan Tim</span>
                </div>
                <div class="reason-text">{narrative['card1']}</div>
            </div>

            <div class="reason-box">
                <div class="reason-head">
                    <span class="reason-icon" style="background:#FAF5FF;color:#7E22CE;">&#8599;</span>
                    <span class="reason-title">Tren 5 Laga Terakhir</span>
                </div>
                <div class="reason-text">{narrative['card2']}</div>
            </div>

            <div class="reason-box">
                <div class="reason-head">
                    <span class="reason-icon" style="background:#EFF6FF;color:#2563EB;">&#8853;</span>
                    <span class="reason-title">Adu Serangan vs Pertahanan</span>
                </div>
                <div class="reason-text">{narrative['card3']}</div>
            </div>
        </div>

        <hr style="margin:1.5rem 0 1rem 0;border:none;border-top:1px solid #E2E8F0;">

        <!-- Header Perbandingan Kondisi Tim -->
        <div class="comp-row header-row">
            <div class="comp-left">
                {team_badge_html(home_team, size=28)}
                <span style="font-size:0.92rem;font-weight:800;color:#0F172A;">{home_team}</span>
                <span style="background:#ECFDF5;color:#047857;font-size:0.7rem;font-weight:700;padding:0.18rem 0.55rem;border-radius:6px;">
                    Tuan Rumah
                </span>
            </div>
            <div class="comp-center">
                <span style="font-size:0.72rem;font-weight:700;letter-spacing:0.06em;color:#64748B;text-transform:uppercase;">
                    PERBANDINGAN KONDISI TIM
                </span>
            </div>
            <div class="comp-right">
                <span style="background:#EFF6FF;color:#1D4ED8;font-size:0.7rem;font-weight:700;padding:0.18rem 0.55rem;border-radius:6px;">
                    Tim Tamu
                </span>
                <span style="font-size:0.92rem;font-weight:800;color:#0F172A;">{away_team}</span>
                {team_badge_html(away_team, size=28)}
            </div>
        </div>

        <!-- Baris 1: Performa 5 Laga Terakhir -->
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

        <!-- Baris 2: Rata-rata Cetak Gol -->
        <div class="comp-row">
            <div class="comp-left">
                <span class="comp-val {gf_home_cls}">{fmt_id(hc['roll5_gf'], 1)} gol/laga</span>
            </div>
            <div class="comp-center">
                <div class="comp-metric-title">Rata-rata Cetak Gol</div>
                <div class="comp-metric-sub">Produktivitas gol dalam 5 pertandingan terakhir</div>
            </div>
            <div class="comp-right">
                <span class="comp-val {gf_away_cls}">{fmt_id(ac['roll5_gf'], 1)} gol/laga</span>
            </div>
        </div>

        <!-- Baris 3: Rata-rata Kebobolan -->
        <div class="comp-row">
            <div class="comp-left">
                <span class="comp-val {ga_home_cls}">{fmt_id(hc['roll5_ga'], 1)} gol/laga</span>
            </div>
            <div class="comp-center">
                <div class="comp-metric-title">Rata-rata Kebobolan</div>
                <div class="comp-metric-sub">Semakin kecil angkanya, pertahanan semakin rapat</div>
            </div>
            <div class="comp-right">
                <span class="comp-val {ga_away_cls}">{fmt_id(ac['roll5_ga'], 1)} gol/laga</span>
            </div>
        </div>

        <!-- Baris 4: Expected Goals (xG) -->
        <div class="comp-row">
            <div class="comp-left">
                <span class="comp-val {xg_home_cls}">{fmt_id(lam_h, 2)} xG</span>
            </div>
            <div class="comp-center">
                <div class="comp-metric-title">Expected Goals (xG) Laga Ini</div>
                <div class="comp-metric-sub">Perkiraan rata-rata gol dari Model Dual Poisson</div>
            </div>
            <div class="comp-right">
                <span class="comp-val {xg_away_cls}">{fmt_id(lam_a, 2)} xG</span>
            </div>
        </div>

        <!-- Baris 5: Tingkat Kekuatan Tim -->
        <div class="comp-row">
            <div class="comp-left">
                <span class="comp-val home-win">{round(str_h)} / 100</span>
                <div class="strength-bar-wrap">
                    <div style="width:{str_h:.1f}%;height:100%;background:#10B981;border-radius:9999px;"></div>
                </div>
            </div>
            <div class="comp-center">
                <div class="comp-metric-title">Tingkat Kekuatan Tim</div>
                <div class="comp-metric-sub">Skor kekuatan keseluruhan saat ini (skala 100)</div>
            </div>
            <div class="comp-right">
                <div class="strength-bar-wrap" style="display:flex;justify-content:flex-end;">
                    <div style="width:{str_a:.1f}%;height:100%;background:#3B82F6;border-radius:9999px;"></div>
                </div>
                <span class="comp-val away-win">{round(str_a)} / 100</span>
            </div>
        </div>
    </div>

    <div style="text-align:center;font-size:0.75rem;color:#94A3B8;margin-top:0.35rem;">
        Prediksi dihitung otomatis menggunakan Model Poisson berdasarkan data performa sebelum pertandingan. Sepak bola tetap memiliki faktor tak terduga di lapangan.
    </div>
    """,
    unsafe_allow_html=True,
)
