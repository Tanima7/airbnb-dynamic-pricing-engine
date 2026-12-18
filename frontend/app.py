from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "cleaned_airbnb_data.csv"
DEFAULT_API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Airbnb Host Pricing Assistant",
    page_icon="🏠",
    layout="wide",
)

# Airbnb Brand Colors:
# Rausch (Coral Red): #FF5A5F | Babu (Teal): #00A699 | Arches (Warm Orange): #FC642D
st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top right, rgba(255, 90, 95, 0.10), transparent 38%),
                        radial-gradient(circle at bottom left, rgba(0, 166, 153, 0.08), transparent 35%),
                        #0D1015;
            color: #F7F8FA;
        }
        .hero-banner {
            background: linear-gradient(135deg, rgba(255, 90, 95, 0.16), rgba(252, 100, 45, 0.10));
            border: 1px solid rgba(255, 90, 95, 0.35);
            border-radius: 16px;
            padding: 20px 24px;
            margin-bottom: 18px;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            color: #FFFFFF;
            margin: 0 0 6px 0;
            letter-spacing: -0.02em;
        }
        .hero-sub {
            color: #C5CCD6;
            font-size: 0.98rem;
            margin: 0;
        }
        .badge-coral {
            display: inline-block;
            background-color: rgba(255, 90, 95, 0.18);
            color: #FF787D;
            border: 1px solid rgba(255, 90, 95, 0.45);
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-bottom: 8px;
        }
        .host-card {
            background: rgba(22, 27, 36, 0.88);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 14px;
            padding: 18px 20px;
            margin-bottom: 14px;
        }
        .tip-box {
            background: rgba(0, 166, 153, 0.11);
            border: 1px solid rgba(0, 166, 153, 0.35);
            border-left: 4px solid #00A699;
            border-radius: 10px;
            padding: 14px 16px;
            color: #E6F7F5;
            margin-top: 10px;
        }
        .warn-box {
            background: rgba(252, 100, 45, 0.12);
            border: 1px solid rgba(252, 100, 45, 0.35);
            border-left: 4px solid #FC642D;
            border-radius: 10px;
            padding: 14px 16px;
            color: #FFF0EA;
            margin-top: 10px;
        }
        [data-testid="stMetric"] {
            background: #151A23;
            border: 1px solid #28303E;
            border-top: 3px solid #FF5A5F;
            padding: 14px 16px;
            border-radius: 12px;
        }
        [data-testid="stMetricLabel"] {
            color: #AAB3C2;
            font-weight: 500;
        }
        [data-testid="stMetricValue"] {
            color: #FFFFFF;
            font-weight: 700;
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #FF5A5F 0%, #FC642D 100%);
            color: #FFFFFF;
            border: none;
            font-weight: 700;
            padding: 0.65rem 1.2rem;
            border-radius: 10px;
            box-shadow: 0 6px 18px rgba(255, 90, 95, 0.28);
        }
        .stButton > button[kind="primary"]:hover {
            filter: brightness(1.06);
            color: #FFFFFF;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
        }
        .stTabs [data-baseweb="tab"] {
            background-color: #151A23;
            border-radius: 10px 10px 0 0;
            padding: 10px 18px;
            color: #B4BCC8;
            font-weight: 600;
        }
        .stTabs [aria-selected="true"] {
            background-color: #1E2532 !important;
            color: #FF5A5F !important;
            border-bottom: 3px solid #FF5A5F !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

BOROUGH_NEIGHBOURHOODS = {
    "Manhattan": ["Midtown", "Harlem", "Upper East Side", "Hell's Kitchen", "East Village"],
    "Brooklyn": ["Williamsburg", "Bedford-Stuyvesant", "Bushwick", "Crown Heights", "Park Slope"],
    "Queens": ["Astoria", "Long Island City", "Flushing", "Jamaica", "Jackson Heights"],
    "Bronx": ["Mott Haven", "Concourse", "Fordham", "Parkchester", "Pelham Bay"],
    "Staten Island": ["St. George", "Stapleton", "New Dorp", "Tottenville", "West Brighton"],
}

PRESETS = {
    "Custom": None,
    "🏙️ Manhattan Studio / Flat": {
        "borough": "Manhattan",
        "nb": "Midtown",
        "room": "Entire home/apt",
        "min_nights": 2,
        "avail": 210,
        "reviews": 35,
        "rpm": 2.1,
        "hosts": 1,
    },
    "🛋️ Cozy Private Room": {
        "borough": "Brooklyn",
        "nb": "Williamsburg",
        "room": "Private room",
        "min_nights": 3,
        "avail": 150,
        "reviews": 42,
        "rpm": 2.6,
        "hosts": 1,
    },
    "📅 Long-Term / Monthly Host": {
        "borough": "Queens",
        "nb": "Astoria",
        "room": "Entire home/apt",
        "min_nights": 30,
        "avail": 300,
        "reviews": 12,
        "rpm": 0.7,
        "hosts": 3,
    },
}


def decode_one_hot(df: pd.DataFrame, prefix: str, base_label: str) -> pd.Series | None:
    cols = [c for c in df.columns if c.startswith(prefix)]
    if not cols:
        return None
    active = df[cols].idxmax(axis=1).str.replace(prefix, "", regex=False)
    all_zero = df[cols].max(axis=1) <= 0
    return active.where(~all_zero, base_label)


@st.cache_data
def load_dataset() -> pd.DataFrame | None:
    if not DATA_PATH.exists():
        return None
    df = pd.read_csv(DATA_PATH)

    if "borough" not in df.columns:
        if "neighbourhood_group" in df.columns:
            df["borough"] = df["neighbourhood_group"].astype(str)
        else:
            decoded_b = decode_one_hot(df, "neighbourhood_group_", "Manhattan")
            if decoded_b is not None:
                df["borough"] = decoded_b

    if "room_category" not in df.columns:
        if "room_type" in df.columns:
            df["room_category"] = df["room_type"].astype(str)
        else:
            decoded_r = decode_one_hot(df, "room_type_", "Entire home/apt")
            if decoded_r is not None:
                df["room_category"] = decoded_r

    if "neighbourhood" not in df.columns:
        nb_cols = [
            c for c in df.columns if c.startswith("neighbourhood_") and not c.startswith("neighbourhood_group_")
        ]
        if nb_cols:
            active_nb = df[nb_cols].idxmax(axis=1).str.replace("neighbourhood_", "", regex=False)
            all_zero_nb = df[nb_cols].max(axis=1) <= 0
            df["neighbourhood"] = active_nb.where(~all_zero_nb, "Midtown")

    if {"price", "availability_365"}.issubset(df.columns) and "estimated_revenue" not in df.columns:
        df["estimated_revenue"] = df["price"] * df["availability_365"]

    return df


def fetch_predict(api_url: str, payload: dict[str, Any]) -> tuple[bool, dict[str, Any] | str]:
    try:
        resp = requests.post(f"{api_url.rstrip('/')}/predict", json=payload, timeout=20)
        if resp.status_code == 200:
            return True, resp.json()
        return False, f"Could not get a price right now ({resp.status_code}). Please check your inputs."
    except requests.RequestException:
        return False, f"Pricing service at {api_url} isn't reachable right now. Make sure the backend is running."


def check_health(api_url: str) -> dict[str, Any] | None:
    try:
        resp = requests.get(f"{api_url.rstrip('/')}/health", timeout=5)
        if resp.status_code == 200:
            return resp.json()
    except requests.RequestException:
        return None
    return None


df = load_dataset()

with st.sidebar:
    st.markdown("### 🏠 Host Helper")
    st.caption("Pick a quick example below to auto-fill sample listing details.")
    preset_choice = st.selectbox("Quick Host Examples", options=list(PRESETS.keys()))

    st.markdown("---")
    with st.expander("Connection Status", expanded=False):
        api_url = st.text_input("Service Address", value=DEFAULT_API_URL)
        health = check_health(api_url)
        if health and health.get("model_loaded"):
            st.markdown(":green[● Ready & Connected]")
        elif health:
            st.markdown(":orange[● Connected (Model Pending)]")
        else:
            st.markdown(":red[● Offline]")
    if "api_url" not in locals():
        api_url = DEFAULT_API_URL

st.markdown(
    """
    <div class="hero-banner">
        <div class="badge-coral">AIRBNB HOST PRICING ASSISTANT</div>
        <div class="hero-title">🏠 Smart Nightly Price Guide</div>
        <p class="hero-sub">
            Find a competitive nightly price for your space without guesswork—built for hosts of all experience levels.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_predict, tab_analytics = st.tabs(["💰 Find My Nightly Price", "📊 Neighborhood & Market Guide"])

# ---------------------------------------------------------------------------
# TAB 1: HOST-FRIENDLY PRICE RECOMMENDER
# ---------------------------------------------------------------------------
with tab_predict:
    preset_data = PRESETS.get(preset_choice)

    borough_options = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]
    room_options = ["Entire home/apt", "Private room", "Shared room"]

    if df is not None and "borough" in df.columns:
        found_b = sorted(df["borough"].dropna().astype(str).unique().tolist())
        if found_b:
            borough_options = found_b

    if df is not None and "room_category" in df.columns:
        found_r = sorted(df["room_category"].dropna().astype(str).unique().tolist())
        if found_r:
            room_options = found_r

    default_borough = preset_data["borough"] if preset_data else borough_options[0]
    b_idx = borough_options.index(default_borough) if default_borough in borough_options else 0

    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    with left_col:
        st.markdown('<div class="host-card">', unsafe_allow_html=True)
        st.markdown("### 1. Tell Us About Your Place")

        selected_borough = st.selectbox(
            "Which borough is your listing in?",
            options=borough_options,
            index=b_idx,
            help="Location is one of the biggest factors in what guests are willing to pay.",
        )

        nb_list: list[str] = []
        if df is not None and {"borough", "neighbourhood"}.issubset(df.columns):
            sub_nb = (
                df.loc[df["borough"].astype(str) == selected_borough, "neighbourhood"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )
            curated = BOROUGH_NEIGHBOURHOODS.get(selected_borough, [])
            nb_list = sorted([n for n in sub_nb if n in curated]) or sorted(sub_nb)

        if not nb_list:
            nb_list = BOROUGH_NEIGHBOURHOODS.get(selected_borough, ["Midtown"])

        default_nb = preset_data["nb"] if preset_data else ("Midtown" if "Midtown" in nb_list else nb_list[0])
        nb_idx = nb_list.index(default_nb) if default_nb in nb_list else 0
        selected_nb = st.selectbox("Which neighborhood?", options=nb_list, index=nb_idx)

        default_room = preset_data["room"] if preset_data else room_options[0]
        r_idx = room_options.index(default_room) if default_room in room_options else 0
        selected_room = st.selectbox(
            "What kind of space are guests booking?",
            options=room_options,
            index=r_idx,
            help="Entire places typically command higher nightly rates than private or shared rooms.",
        )

        c1, c2 = st.columns(2)
        with c1:
            minimum_nights = st.number_input(
                "Minimum stay (nights)",
                min_value=1,
                max_value=365,
                value=preset_data["min_nights"] if preset_data else 3,
                step=1,
                help="Shorter minimum stays (like 2–5 nights) often attract more weekend and short-trip bookings.",
            )
            number_of_reviews = st.number_input(
                "Total past reviews",
                min_value=0,
                max_value=2000,
                value=preset_data["reviews"] if preset_data else 25,
                step=1,
                help="Enter 0 if your listing is brand new.",
            )
        with c2:
            availability_365 = st.slider(
                "Open days per year",
                min_value=0,
                max_value=365,
                value=preset_data["avail"] if preset_data else 180,
                help="How many days a year your calendar is open for guests.",
            )
            reviews_per_month = st.number_input(
                "Average reviews per month",
                min_value=0.0,
                max_value=100.0,
                value=preset_data["rpm"] if preset_data else 1.8,
                step=0.1,
                format="%.2f",
                help="A rough monthly review pace (0.0 if new).",
            )

        host_listings_count = st.number_input(
            "How many listings do you manage?",
            min_value=1,
            max_value=500,
            value=preset_data["hosts"] if preset_data else 1,
            step=1,
        )

        submitted = st.button("Get My Recommended Price", type="primary", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="host-card">', unsafe_allow_html=True)
        st.markdown("### 2. Your Suggested Nightly Rate")

        if submitted:
            payload = {
                "neighbourhood_group": selected_borough,
                "neighbourhood": selected_nb,
                "room_type": selected_room,
                "minimum_nights": int(minimum_nights),
                "number_of_reviews": int(number_of_reviews),
                "reviews_per_month": float(reviews_per_month),
                "calculated_host_listings_count": int(host_listings_count),
                "availability_365": int(availability_365),
            }
            ok, result = fetch_predict(api_url, payload)
            if ok and isinstance(result, dict):
                rec_price = float(result.get("recommended_nightly_price_usd", 0.0))
                price_range = result.get("suggested_range_usd", {})
                low_price = float(price_range.get("min_nightly_usd", round(rec_price * 0.9, 2)))
                high_price = float(price_range.get("max_nightly_usd", round(rec_price * 1.1, 2)))

                m1, m2, m3 = st.columns(3)
                m1.metric("Sweet-Spot Rate", f"${rec_price:,.2f}")
                m2.metric("Budget / Weekday", f"${low_price:,.2f}")
                m3.metric("Peak / Weekend", f"${high_price:,.2f}")

                st.markdown(
                    f"""
                    <div class="tip-box">
                        <strong>Host Tip:</strong> For a <strong>{selected_room}</strong> in
                        <strong>{selected_nb}, {selected_borough}</strong>, starting around
                        <strong>${rec_price:,.2f} / night</strong> balances bookings and earnings.
                        Try <strong>${low_price:,.2f}</strong> on quieter weekdays and up to
                        <strong>${high_price:,.2f}</strong> during busy weekends or peak dates.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if minimum_nights >= 14:
                    st.markdown(
                        """
                        <div class="warn-box">
                            <strong>Stay Length Note:</strong> Higher minimum-night rules can narrow your guest pool.
                            Testing a shorter stay minimum during slower months can help boost booking frequency.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                if df is not None and {"borough", "room_category", "price"}.issubset(df.columns):
                    comp = df[
                        (df["borough"] == selected_borough)
                        & (df["room_category"] == selected_room)
                    ]["price"]
                    if not comp.empty:
                        st.markdown("#### How Your Rate Compares Nearby")
                        bench_df = pd.DataFrame(
                            {
                                "Nightly Price (USD)": [round(float(comp.mean()), 2), rec_price],
                            },
                            index=[f"Avg {selected_room} ({selected_borough})", "Your Suggested Rate"],
                        )
                        st.bar_chart(bench_df, color="#FF5A5F", height=220)
            else:
                st.error(str(result))
        else:
            st.markdown(
                """
                <div class="tip-box">
                    <strong>How it works:</strong> Select a quick example on the left or enter your space's details,
                    then click <strong>Get My Recommended Price</strong> to see a suggested nightly rate and a
                    friendly range for weekdays vs. busy nights.
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# TAB 2: SIMPLE MARKET & NEIGHBORHOOD GUIDE
# ---------------------------------------------------------------------------
with tab_analytics:
    if df is None:
        st.warning(f"Could not find `{DATA_PATH}` for market insights.")
    else:
        st.markdown('<div class="host-card">', unsafe_allow_html=True)
        st.markdown("### Filter Market View")
        f1, f2, f3 = st.columns(3)
        all_boroughs = sorted(df["borough"].dropna().astype(str).unique().tolist()) if "borough" in df.columns else []
        all_rooms = sorted(df["room_category"].dropna().astype(str).unique().tolist()) if "room_category" in df.columns else []

        with f1:
            filt_boroughs = st.multiselect("Boroughs", options=all_boroughs, default=all_boroughs)
        with f2:
            filt_rooms = st.multiselect("Space Types", options=all_rooms, default=all_rooms)
        with f3:
            max_price_val = int(min(10000, df["price"].max())) if "price" in df.columns else 1000
            price_cap = st.slider(
                "Show listings up to ($ / night)",
                min_value=50,
                max_value=max(100, max_price_val),
                value=max(100, max_price_val),
            )
        st.markdown("</div>", unsafe_allow_html=True)

        filtered = df.copy()
        if "borough" in filtered.columns:
            filtered = filtered[filtered["borough"].astype(str).isin(filt_boroughs)]
        if "room_category" in filtered.columns:
            filtered = filtered[filtered["room_category"].astype(str).isin(filt_rooms)]
        if "price" in filtered.columns:
            filtered = filtered[filtered["price"] <= price_cap]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Listings Shown", f"{len(filtered):,}")
        k2.metric(
            "Typical Nightly Price",
            f"${filtered['price'].mean():,.2f}" if "price" in filtered.columns and not filtered.empty else "$0.00",
        )
        k3.metric(
            "Avg Open Days / Year",
            f"{filtered['availability_365'].mean():.0f} days"
            if "availability_365" in filtered.columns and not filtered.empty
            else "0 days",
        )
        k4.metric(
            "Avg Monthly Reviews",
            f"{filtered['reviews_per_month'].mean():.1f}"
            if "reviews_per_month" in filtered.columns and not filtered.empty
            else "0.0",
        )

        st.markdown("")
        c_left, c_right = st.columns(2, gap="large")

        with c_left:
            st.markdown('<div class="host-card">', unsafe_allow_html=True)
            st.markdown("#### Estimated Yearly Revenue by Space Type")
            if {"room_category", "estimated_revenue"}.issubset(filtered.columns) and not filtered.empty:
                rev_room = (
                    filtered.groupby("room_category")["estimated_revenue"]
                    .sum()
                    .sort_values(ascending=False)
                )
                st.bar_chart(rev_room, color="#FF5A5F", height=260)

            st.markdown("#### Average Nightly Price by Borough")
            if {"borough", "price"}.issubset(filtered.columns) and not filtered.empty:
                avg_borough = (
                    filtered.groupby("borough")["price"]
                    .mean()
                    .sort_values(ascending=False)
                    .round(2)
                )
                st.bar_chart(avg_borough, color="#00A699", height=260)
            st.markdown("</div>", unsafe_allow_html=True)

        with c_right:
            st.markdown('<div class="host-card">', unsafe_allow_html=True)
            st.markdown("#### Estimated Yearly Revenue by Borough")
            if {"borough", "estimated_revenue"}.issubset(filtered.columns) and not filtered.empty:
                rev_borough = (
                    filtered.groupby("borough")["estimated_revenue"]
                    .sum()
                    .sort_values(ascending=False)
                )
                st.bar_chart(rev_borough, color="#FC642D", height=260)

            st.markdown("#### Watch Out: High Price, Low Review Pace")
            st.caption("Listings priced over $300/night with under 0.5 reviews/month—often priced too high for current demand.")
            if {"price", "reviews_per_month"}.issubset(filtered.columns):
                overpriced = filtered[(filtered["price"] > 300) & (filtered["reviews_per_month"] < 0.5)]
                st.info(f"**{len(overpriced):,}** listings in this view fit that high-price / low-review pattern.")
                display_cols = [
                    c
                    for c in ["name", "borough", "neighbourhood", "room_category", "price", "reviews_per_month", "availability_365"]
                    if c in overpriced.columns
                ]
                if not overpriced.empty and display_cols:
                    st.dataframe(overpriced[display_cols].head(12), use_container_width=True, hide_index=True)
            st.markdown("</div>", unsafe_allow_html=True)