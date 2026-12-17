"""
MyTravelHelper — Multilingual AI Travel Assistant Web UI (Streamlit).

Clean, user-friendly interface supporting:
- Travel Review Insights (Overall Sentiment, Aspect Sentiment & Topics)
- Smart Travel Request Assistant (Intent & Key Information Extraction)
- Batch Multi-Review Dashboard
- Bilingual English <-> Vietnamese Passage Translator with Direction Swap
- Authenticated Travel Package Booking & VNPAY Payment
"""

from __future__ import annotations

import html
import os
import secrets
import time
from typing import Any, Dict, List

import altair as alt
import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

from firebase_service import firebase_sign_in, firebase_sign_up
from nlp_service import (
    analyze_request_with_translation,
    analyze_review_with_translation,
    load_ner_pipeline,
    load_sentiment_pipeline,
    load_zeroshot_pipeline,
)
from translation_service import SUPPORTED_DIRECTION_LABELS, translate_text
from vnpay_service import TRAVEL_PACKAGES, describe_response_code

load_dotenv()
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
RETURN_BASE_URL = os.getenv("VNP_RETURN_URL", "http://localhost:8501").rstrip("/")

# ---------------------------------------------------------------------------
# Page Setup & Cached Resource Loaders
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="MyTravelHelper | Trợ lý Du lịch Thông minh",
    page_icon="🌍",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def _get_session_store() -> Dict[str, Dict[str, Any]]:
    """Short-lived in-memory store to preserve signed-in state across same-tab VNPAY redirects."""
    return {}


@st.cache_resource(show_spinner=False)
def get_sentiment_model():
    return load_sentiment_pipeline()


@st.cache_resource(show_spinner=False)
def get_zeroshot_model():
    return load_zeroshot_pipeline()


@st.cache_resource(show_spinner=False)
def get_ner_model():
    return load_ner_pipeline()


# ---------------------------------------------------------------------------
# Sample Presets & Friendly Display Helpers
# ---------------------------------------------------------------------------

SAMPLE_REVIEWS: Dict[str, str] = {
    "🇻🇳 Khách sạn Đà Nẵng (Khen & chê đan xen)": (
        "Phòng ốc rất sạch sẽ và rộng rãi, nhân viên lễ tân nhiệt tình hỗ trợ nhận phòng sớm, "
        "nhưng đồ ăn sáng quá dở và giá phòng hơi đắt so với mặt bằng chung."
    ),
    "🇬🇧 Resort & Hotel Review (Mixed Feedback)": (
        "The hotel room was spotless and spacious with super friendly staff, "
        "but the breakfast buffet was terrible and the price was way too expensive."
    ),
    "🇻🇳 Đánh giá chuyến bay (Trễ chuyến & Dịch vụ)": (
        "Chuyến bay bị trễ hơn 3 tiếng ở sân bay làm lịch trình đảo lộn hết, "
        "chỗ ngồi khá chật nhưng bù lại tiếp viên hàng không phục vụ rất lịch sự."
    ),
    "🇬🇧 Positive Beach Resort Review": (
        "Amazing beachfront location just a 2-minute walk to the sea! The suite was super clean, "
        "the seafood dinner was delicious, and the room rate was very reasonable."
    ),
    "🇫🇷 Đánh giá bằng Tiếng Pháp (French)": (
        "La chambre était très propre et calme avec une vue magnifique sur la mer, "
        "mais le petit-déjeuner était froid et trop cher."
    ),
}

SAMPLE_REQUESTS: Dict[str, str] = {
    "🇻🇳 Đặt phòng khách sạn tại Đà Nẵng": (
        "Tôi là Nguyễn Văn An, đặt giúp tôi phòng khách sạn 4 sao gần biển Đà Nẵng "
        "cho 2 người vào thứ Sáu tuần sau với giá dưới 2 triệu."
    ),
    "🇬🇧 Book International Flight": (
        "Book a flight with Singapore Airlines from London to Tokyo for Sarah Connor on May 15 under $850."
    ),
    "🇻🇳 Gợi ý lịch trình du lịch tự túc": (
        "Tư vấn giúp mình lịch trình tham quan Đà Lạt 3 ngày 2 đêm cho 4 khách thích săn mây và cà phê đẹp."
    ),
    "🇬🇧 Check Visa & Weather Requirements": (
        "What visa documents and winter clothing do I need to travel from Hanoi to Kyoto next month?"
    ),
    "🇻🇳 Đổi / Hủy vé máy bay": (
        "Tôi muốn đổi lịch hoặc hủy vé Vietnam Airlines đi Phú Quốc ngày mai của hành khách Trần Minh Tuấn."
    ),
}

BATCH_DEFAULT_REVIEWS = "\n".join(
    [
        "Phòng khách sạn cực kỳ sạch đẹp, gần biển Mỹ Khê, nhân viên chu đáo và giá rất hợp lý!",
        "The flight was delayed for 4 hours, luggage was lost, and customer service at the counter was rude.",
        "Vị trí trung tâm thuận tiện đi lại nhưng phòng cách âm kém, hơi ồn và bữa sáng ít món.",
        "Wonderful boutique hotel in Hoi An! Delicious local breakfast and super kind host.",
    ]
)

ENTITY_COLORS: Dict[str, str] = {
    "LOC": "#dbeafe",
    "ORG": "#fae8ff",
    "PER": "#dcfce7",
    "DATE_TIME": "#fef3c7",
    "DATE": "#fef3c7",
    "BUDGET": "#fee2e2",
    "DURATION": "#e0e7ff",
    "HOTEL_RATING": "#fce7f3",
    "PARTY_SIZE": "#ccfbf1",
}

ENTITY_FRIENDLY_TAGS_VI: Dict[str, str] = {
    "LOC": "Địa điểm",
    "ORG": "Hãng / Tổ chức",
    "PER": "Hành khách",
    "DATE_TIME": "Thời gian",
    "DATE": "Ngày tháng",
    "BUDGET": "Ngân sách",
    "DURATION": "Thời lượng",
    "HOTEL_RATING": "Hạng sao",
    "PARTY_SIZE": "Số lượng",
}

ENTITY_FRIENDLY_TAGS_EN: Dict[str, str] = {
    "LOC": "Location",
    "ORG": "Organization",
    "PER": "Traveler",
    "DATE_TIME": "Date / Time",
    "DATE": "Date",
    "BUDGET": "Budget",
    "DURATION": "Duration",
    "HOTEL_RATING": "Star Rating",
    "PARTY_SIZE": "Guests / Rooms",
}


def format_order_status(status: str, is_vi: bool) -> str:
    mapping_vi = {
        "paid": "✅ Đã thanh toán",
        "pending": "⏳ Chờ thanh toán",
        "failed": "❌ Chưa thành công",
    }
    mapping_en = {
        "paid": "✅ Paid",
        "pending": "⏳ Pending",
        "failed": "❌ Failed",
    }
    table = mapping_vi if is_vi else mapping_en
    return table.get(str(status).lower(), str(status))


def render_highlighted_entities(text: str, entities: List[Dict], is_vi: bool = True) -> str:
    """Render clean, user-friendly inline highlights for extracted travel details."""
    if not entities:
        return f"<div style='padding:12px;border-radius:8px;background:#f8fafc;color:#1e293b;'>{html.escape(text)}</div>"

    clean_spans = []
    last_end = -1
    for ent in sorted(entities, key=lambda x: (x["start"], -(x["end"] - x["start"]))):
        if ent["start"] >= last_end:
            clean_spans.append(ent)
            last_end = ent["end"]

    tag_map = ENTITY_FRIENDLY_TAGS_VI if is_vi else ENTITY_FRIENDLY_TAGS_EN
    parts: List[str] = []
    cursor = 0
    for ent in clean_spans:
        if ent["start"] > cursor:
            parts.append(html.escape(text[cursor:ent["start"]]))
        bg = ENTITY_COLORS.get(ent["type"], "#e2e8f0")
        span_txt = html.escape(text[ent["start"]:ent["end"]])
        label_txt = html.escape(tag_map.get(ent["type"], ent["type"]))
        parts.append(
            f"<mark style='background:{bg};color:#0f172a;padding:2px 7px;margin:0 2px;"
            f"border-radius:6px;font-weight:600;'>{span_txt} "
            f"<span style='font-size:0.74em;opacity:0.75;font-weight:700;'>({label_txt})</span></mark>"
        )
        cursor = ent["end"]
    if cursor < len(text):
        parts.append(html.escape(text[cursor:]))

    return (
        "<div style='padding:14px;border-radius:10px;border:1px solid #cbd5e1;"
        "background:#ffffff;color:#0f172a;line-height:2.0;font-size:1.02rem;'>"
        + "".join(parts)
        + "</div>"
    )


# ---------------------------------------------------------------------------
# Sidebar Controls (Minimal & Clean)
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🌍 MyTravelHelper")
    ui_lang = st.radio(
        "Ngôn ngữ / Language",
        options=["🇻🇳 Tiếng Việt", "🇬🇧 English"],
        index=0,
    )
    is_vi = ui_lang.startswith("🇻🇳")
    st.caption(
        "Trợ lý du lịch đa ngôn ngữ thông minh"
        if is_vi
        else "Smart Multilingual Travel Assistant"
    )

    st.divider()
    with st.expander("⚙️ Tùy chỉnh nâng cao" if is_vi else "⚙️ Advanced Preferences", expanded=False):
        auto_translate = st.checkbox(
            "Tự động hỗ trợ dịch ngôn ngữ khi phân tích"
            if is_vi
            else "Auto-translate non-English input for analysis",
            value=True,
        )
        topic_threshold = st.slider(
            "Độ nhạy nhận diện chủ đề" if is_vi else "Topic sensitivity threshold",
            min_value=0.30,
            max_value=0.85,
            value=0.50,
            step=0.05,
        )

# ---------------------------------------------------------------------------
# Main Header
# ---------------------------------------------------------------------------

st.title(
    "🌍 MyTravelHelper — Trợ lý Du lịch Thông minh"
    if is_vi
    else "🌍 MyTravelHelper — Smart Travel Assistant"
)
st.markdown(
    "Phân tích đánh giá khách sạn, thấu hiểu yêu cầu đặt dịch vụ, dịch thuật Anh ↔ Việt "
    "và đặt gói du lịch trực tuyến chỉ trong một ứng dụng."
    if is_vi
    else "Analyze travel reviews, understand trip requests, translate English ↔ Vietnamese passages, "
    "and book travel packages online—all in one place."
)

# ---------------------------------------------------------------------------
# Session Restoration & Payment Return Result Banner
# ---------------------------------------------------------------------------

query_params = dict(st.query_params)
session_store = _get_session_store()

if "fb_user" not in st.session_state:
    st.session_state["fb_user"] = None

# Restore user session seamlessly when returning from VNPAY in the same tab
incoming_sid = str(query_params.get("sid", "") or "").strip()
if incoming_sid and not st.session_state["fb_user"]:
    stored_entry = session_store.get(incoming_sid)
    if stored_entry and stored_entry.get("expires_at", 0) > time.time():
        st.session_state["fb_user"] = stored_entry["user"]
        st.session_state["auth_sid"] = incoming_sid

has_vnp_return = "vnp_TxnRef" in query_params and "vnp_ResponseCode" in query_params
if has_vnp_return:
    st.session_state["active_page"] = "payment"

if has_vnp_return:
    with st.container(border=True):
        st.subheader(
            "🧾 Kết quả thanh toán đơn hàng"
            if is_vi
            else "🧾 Payment Receipt"
        )
        vnp_code = str(query_params.get("vnp_ResponseCode", ""))
        vnp_txn = str(query_params.get("vnp_TxnRef", ""))
        vnp_amt_raw = str(query_params.get("vnp_Amount", "0"))
        vnp_amt_vnd = int(vnp_amt_raw) // 100 if vnp_amt_raw.isdigit() else 0

        verified_info = None
        try:
            ver_resp = requests.get(
                f"{BACKEND_URL}/api/vnpay/verify-return",
                params=query_params,
                timeout=8,
            )
            if ver_resp.status_code == 200:
                verified_info = ver_resp.json()
        except Exception:
            verified_info = None

        if verified_info is not None:
            if verified_info.get("is_success"):
                st.success(
                    f"✅ **{'Thanh toán thành công!' if is_vi else 'Payment Successful!'}** "
                    f"{'Mã đơn hàng' if is_vi else 'Order ID'}: `{vnp_txn}` | "
                    f"{'Số tiền' if is_vi else 'Amount'}: **{vnp_amt_vnd:,} VND**"
                )
            elif not verified_info.get("valid_signature"):
                st.error(
                    f"❌ **{'Không thể xác thực kết quả giao dịch.' if is_vi else 'Unable to verify transaction result.'}** "
                    f"(`{vnp_txn}`)"
                )
            else:
                st.warning(
                    f"⚠️ **{'Giao dịch chưa hoàn tất' if is_vi else 'Payment Not Completed'}** — "
                    f"{verified_info.get('message', describe_response_code(vnp_code))} "
                    f"(`{vnp_txn}`)"
                )
        else:
            msg_fallback = describe_response_code(vnp_code)
            if vnp_code == "00":
                st.success(
                    f"✅ **{'Thanh toán thành công!' if is_vi else 'Payment Successful!'}** "
                    f"`{vnp_txn}` | **{vnp_amt_vnd:,} VND**"
                )
            else:
                st.warning(f"⚠️ `{vnp_txn}` — {msg_fallback}")

        st.caption(
            "Trạng thái đơn hàng sẽ tự động đồng bộ sau khi cổng thanh toán xác nhận giao dịch."
            if is_vi
            else "Your order status updates automatically once confirmed by the payment gateway."
        )
        if st.button("Đóng thông báo" if is_vi else "Dismiss"):
            # Clear VNPAY query params while keeping signed-in session intact on the Payment tab
            for k in list(st.query_params.keys()):
                if k.startswith("vnp_"):
                    del st.query_params[k]
            st.session_state["active_page"] = "payment"
            st.rerun()

# ---------------------------------------------------------------------------
# Top Navigation Bar (Preserves active page across VNPAY redirects)
# ---------------------------------------------------------------------------

NAV_PAGES = ["review", "request", "batch", "translate", "payment"]
NAV_LABELS_VI = {
    "review": "📝 Đánh giá Du lịch",
    "request": "🧭 Trợ lý Yêu cầu",
    "batch": "📊 Thống kê Nhiều đánh giá",
    "translate": "🌐 Dịch thuật (Anh ↔ Việt)",
    "payment": "💳 Đặt gói & Thanh toán",
}
NAV_LABELS_EN = {
    "review": "📝 Review Insights",
    "request": "🧭 Travel Request",
    "batch": "📊 Batch Reviews",
    "translate": "🌐 Translator (EN ↔ VI)",
    "payment": "💳 Booking & Payment",
}

if "active_page" not in st.session_state or st.session_state["active_page"] not in NAV_PAGES:
    st.session_state["active_page"] = "review"

nav_labels = NAV_LABELS_VI if is_vi else NAV_LABELS_EN
active_page = st.segmented_control(
    "Navigation",
    options=NAV_PAGES,
    format_func=lambda k: nav_labels[k],
    key="active_page",
    label_visibility="collapsed",
    width="stretch",
)
if active_page is None:
    active_page = "review"

# ---------------------------------------------------------------------------
# TAB 1: Travel Review Analyzer
# ---------------------------------------------------------------------------

if active_page == "review":
    st.subheader(
        "Phân tích Cảm xúc, Khía cạnh Dịch vụ & Chủ đề Đánh giá"
        if is_vi
        else "Travel Review Sentiment, Service Aspects & Topics"
    )

    preset_choice = st.selectbox(
        "Chọn nhanh đánh giá mẫu (hoặc tự nhập bên dưới):" if is_vi else "Choose a sample review (or type your own):",
        options=["-- Tự nhập văn bản --" if is_vi else "-- Custom Input --"] + list(SAMPLE_REVIEWS.keys()),
        index=1,
    )
    default_review = (
        SAMPLE_REVIEWS[preset_choice]
        if preset_choice in SAMPLE_REVIEWS
        else SAMPLE_REVIEWS["🇻🇳 Khách sạn Đà Nẵng (Khen & chê đan xen)"]
    )

    review_input = st.text_area(
        "Nội dung đánh giá (hỗ trợ Tiếng Việt, Tiếng Anh, Tiếng Pháp...):"
        if is_vi
        else "Enter travel review (Vietnamese, English, French, etc.):",
        value=default_review,
        height=115,
    )

    col_opt1, col_opt2 = st.columns([1, 1])
    with col_opt1:
        enable_absa = st.checkbox(
            "Phân tích chi tiết theo từng khía cạnh (phòng, giá, đồ ăn, dịch vụ...)"
            if is_vi
            else "Analyze individual service aspects (rooms, price, food, service...)",
            value=True,
        )
    with col_opt2:
        enable_topics = st.checkbox(
            "Nhận diện các chủ đề được nhắc tới"
            if is_vi
            else "Detect mentioned travel topics",
            value=True,
        )

    if st.button(
        "🔍 Phân tích đánh giá" if is_vi else "🔍 Analyze Review",
        type="primary",
        width="stretch",
    ):
        if not review_input.strip():
            st.warning("Vui lòng nhập nội dung đánh giá!" if is_vi else "Please enter a review!")
        else:
            t_start = time.time()
            with st.spinner("Đang phân tích đánh giá..." if is_vi else "Analyzing review..."):
                sent_pipe = get_sentiment_model()
                zs_pipe = get_zeroshot_model() if (enable_absa or enable_topics) else None
                review_out = analyze_review_with_translation(
                    review_input,
                    sent_pipe,
                    zs_pipe=zs_pipe,
                    topic_threshold=topic_threshold,
                    enable_absa=enable_absa,
                    enable_topics=enable_topics,
                    use_translation=auto_translate,
                )
                tr_info = review_out["translation"]
                sent_result = review_out["sentiment"]
                absa_results = review_out["aspects"]
                topic_results = review_out["topics"]

            elapsed = time.time() - t_start
            st.success(
                f"Phân tích hoàn tất ({elapsed:.1f}s)"
                if is_vi
                else f"Analysis complete ({elapsed:.1f}s)"
            )

            if tr_info.get("was_translated"):
                with st.expander(
                    f"🌐 Đã nhận diện ngôn ngữ: {tr_info['detected_lang_name']} (xem bản dịch hỗ trợ)"
                    if is_vi
                    else f"🌐 Detected language: {tr_info['detected_lang_name']} (view English translation)",
                    expanded=False,
                ):
                    st.write(tr_info["nlp_text"])

            # --- Section A: Overall Sentiment ---
            st.markdown("#### 1️⃣ Cảm xúc tổng thể" if is_vi else "#### 1️⃣ Overall Sentiment")
            m1, m2, m3 = st.columns(3)
            stars_str = "⭐" * sent_result["stars"] + "☆" * (5 - sent_result["stars"])
            m1.metric(
                "Đánh giá chung" if is_vi else "Overall Rating",
                sent_result["label_vi"] if is_vi else sent_result["label"],
                sent_result["polarity"],
            )
            m2.metric(
                "Điểm trung bình" if is_vi else "Estimated Score",
                f"{sent_result['weighted_stars']} / 5.0",
                stars_str,
            )
            m3.metric(
                "Độ tin cậy" if is_vi else "Confidence",
                f"{sent_result['confidence'] * 100:.1f}%",
            )

            dist_df = pd.DataFrame(sent_result["distribution"])
            dist_chart = (
                alt.Chart(dist_df)
                .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
                .encode(
                    x=alt.X(
                        "score:Q",
                        title="Xác suất" if is_vi else "Probability",
                        scale=alt.Scale(domain=[0, 1]),
                    ),
                    y=alt.Y(
                        "label_vi:N" if is_vi else "label:N",
                        sort=[d["label_vi" if is_vi else "label"] for d in sent_result["distribution"]],
                        title=None,
                    ),
                    color=alt.Color(
                        "stars:O",
                        scale=alt.Scale(
                            domain=[1, 2, 3, 4, 5],
                            range=["#ef4444", "#f97316", "#eab308", "#22c55e", "#15803d"],
                        ),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip("label_vi" if is_vi else "label", title="Mức độ" if is_vi else "Level"),
                        alt.Tooltip("score:Q", format=".1%", title="Tỷ lệ" if is_vi else "Score"),
                    ],
                )
                .properties(height=165)
            )
            st.altair_chart(dist_chart, width="stretch")

            # --- Section B: Service Aspect Sentiment ---
            if enable_absa:
                st.markdown(
                    "#### 2️⃣ Cảm xúc theo từng khía cạnh dịch vụ"
                    if is_vi
                    else "#### 2️⃣ Sentiment by Service Aspect"
                )
                if not absa_results:
                    st.info(
                        "Không phát hiện khía cạnh dịch vụ cụ thể nào trong bài đánh giá."
                        if is_vi
                        else "No specific service aspects detected in this review."
                    )
                else:
                    cols = st.columns(min(3, len(absa_results)))
                    badge_styles = {
                        "Positive": ("🟢 Tích cực" if is_vi else "🟢 Positive", "#dcfce7", "#166534"),
                        "Negative": ("🔴 Tiêu cực" if is_vi else "🔴 Negative", "#fee2e2", "#991b1b"),
                        "Neutral": ("🟡 Trung lập" if is_vi else "🟡 Neutral", "#fef9c3", "#854d0e"),
                    }
                    for idx, item in enumerate(absa_results):
                        badge_txt, bg_col, fg_col = badge_styles.get(item["polarity"], badge_styles["Neutral"])
                        title_txt = item["aspect_vi"] if is_vi else item["aspect_en"]
                        with cols[idx % len(cols)]:
                            st.markdown(
                                f"""
                                <div style="border:1px solid #e2e8f0;border-radius:12px;padding:14px;margin-bottom:12px;background:#ffffff;">
                                    <div style="font-weight:700;font-size:1.05rem;color:#0f172a;margin-bottom:6px;">
                                        {item['icon']} {html.escape(title_txt)}
                                    </div>
                                    <span style="background:{bg_col};color:{fg_col};padding:3px 9px;border-radius:999px;font-size:0.82rem;font-weight:700;">
                                        {badge_txt} ({item['confidence']*100:.0f}%)
                                    </span>
                                    <div style="margin-top:9px;font-size:0.86rem;color:#475569;font-style:italic;">
                                        “{html.escape(item['evidence'])}”
                                    </div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

            # --- Section C: Detected Topics ---
            if enable_topics:
                st.markdown(
                    "#### 3️⃣ Chủ đề được nhắc tới"
                    if is_vi
                    else "#### 3️⃣ Mentioned Travel Topics"
                )
                detected_only = [t for t in topic_results if t["detected"]]
                if detected_only:
                    pills_html = " ".join(
                        f"<span style='display:inline-block;background:#eff6ff;color:#1d4ed8;border:1px solid #bfdbfe;"
                        f"padding:4px 11px;margin:3px;border-radius:999px;font-weight:600;font-size:0.9rem;'>"
                        f"{t['icon']} {html.escape(t['topic_vi'] if is_vi else t['topic_en'])} ({t['score']*100:.0f}%)</span>"
                        for t in detected_only
                    )
                    st.markdown(pills_html, unsafe_allow_html=True)
                else:
                    st.info(
                        "Không phát hiện chủ đề nổi bật nào."
                        if is_vi
                        else "No prominent travel topics detected."
                    )

                topic_df = pd.DataFrame(topic_results)
                topic_df["display_name"] = topic_df["topic_vi" if is_vi else "topic_en"]
                t_chart = (
                    alt.Chart(topic_df)
                    .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                    .encode(
                        x=alt.X(
                            "score:Q",
                            title="Mức độ liên quan" if is_vi else "Relevance Score",
                            scale=alt.Scale(domain=[0, 1]),
                        ),
                        y=alt.Y("display_name:N", sort="-x", title=None),
                        color=alt.condition(
                            alt.datum.detected,
                            alt.value("#2563eb"),
                            alt.value("#cbd5e1"),
                        ),
                        tooltip=[
                            alt.Tooltip("display_name:N", title="Chủ đề" if is_vi else "Topic"),
                            alt.Tooltip("score:Q", format=".0%", title="Mức độ" if is_vi else "Relevance"),
                        ],
                    )
                    .properties(height=230)
                )
                st.altair_chart(t_chart, width="stretch")

# ---------------------------------------------------------------------------
# TAB 2: Smart Travel Request Assistant
# ---------------------------------------------------------------------------

if active_page == "request":
    st.subheader(
        "Hiểu Nhu cầu & Trích xuất Thông tin Chuyến đi"
        if is_vi
        else "Understand Travel Requests & Key Trip Details"
    )

    req_preset = st.selectbox(
        "Chọn câu yêu cầu mẫu (hoặc tự nhập yêu cầu của bạn):"
        if is_vi
        else "Choose a sample request (or write your own):",
        options=["-- Tự nhập yêu cầu --" if is_vi else "-- Custom Request --"] + list(SAMPLE_REQUESTS.keys()),
        index=1,
    )
    default_req = (
        SAMPLE_REQUESTS[req_preset]
        if req_preset in SAMPLE_REQUESTS
        else SAMPLE_REQUESTS["🇻🇳 Đặt phòng khách sạn tại Đà Nẵng"]
    )

    request_input = st.text_area(
        "Nhập câu hỏi hoặc nhu cầu du lịch của bạn:"
        if is_vi
        else "Enter your travel question or booking request:",
        value=default_req,
        height=100,
    )

    if st.button(
        "🧭 Phân tích yêu cầu" if is_vi else "🧭 Analyze Request",
        type="primary",
        width="stretch",
    ):
        if not request_input.strip():
            st.warning("Vui lòng nhập yêu cầu!" if is_vi else "Please enter a request!")
        else:
            t_start = time.time()
            with st.spinner("Đang phân tích nhu cầu chuyến đi..." if is_vi else "Analyzing your request..."):
                zs_pipe = get_zeroshot_model()
                ner_pipe = get_ner_model()
                req_res = analyze_request_with_translation(
                    request_input,
                    zs_pipe,
                    ner_pipe,
                    use_translation=auto_translate,
                )

            elapsed = time.time() - t_start
            top = req_res["top_intent"]
            tr_req = req_res["translation"]
            st.success(
                f"Đã xử lý xong ({elapsed:.1f}s)"
                if is_vi
                else f"Done ({elapsed:.1f}s)"
            )

            if tr_req.get("was_translated"):
                with st.expander(
                    f"🌐 Đã nhận diện ngôn ngữ: {tr_req['detected_lang_name']} (xem bản dịch hỗ trợ)"
                    if is_vi
                    else f"🌐 Detected language: {tr_req['detected_lang_name']} (view English translation)",
                    expanded=False,
                ):
                    st.write(tr_req["nlp_text"])

            c1, c2 = st.columns([1.3, 1])
            with c1:
                st.markdown("#### 🎯 Nhu cầu chính" if is_vi else "#### 🎯 Primary Request")
                st.info(
                    f"**{top['icon']} {top['intent_vi'] if is_vi else top['intent_en']}** "
                    f"(**{top['score']*100:.0f}%**)\n\n"
                    f"💡 **{'Gợi ý hỗ trợ' if is_vi else 'Suggested Next Step'}:** "
                    f"{top['suggested_action_vi'] if is_vi else top['suggested_action']}"
                )

                st.markdown(
                    "#### 🏷️ Thông tin nổi bật trong câu"
                    if is_vi
                    else "#### 🏷️ Highlighted Trip Details"
                )
                st.markdown(
                    render_highlighted_entities(request_input, req_res["entities"], is_vi=is_vi),
                    unsafe_allow_html=True,
                )

            with c2:
                st.markdown("#### 📊 Mức độ phù hợp các nhu cầu" if is_vi else "#### 📊 Request Likelihood")
                intent_df = pd.DataFrame(req_res["all_intents"])
                intent_df["name"] = intent_df["intent_vi" if is_vi else "intent_en"]
                ic = (
                    alt.Chart(intent_df)
                    .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                    .encode(
                        x=alt.X(
                            "score:Q",
                            title="Độ phù hợp" if is_vi else "Confidence",
                            scale=alt.Scale(domain=[0, 1]),
                        ),
                        y=alt.Y("name:N", sort="-x", title=None),
                        color=alt.condition(
                            alt.datum.code == top["code"],
                            alt.value("#0d9488"),
                            alt.value("#cbd5e1"),
                        ),
                        tooltip=[
                            alt.Tooltip("name:N", title="Nhu cầu" if is_vi else "Intent"),
                            alt.Tooltip("score:Q", format=".0%", title="Độ tin cậy" if is_vi else "Confidence"),
                        ],
                    )
                    .properties(height=210)
                )
                st.altair_chart(ic, width="stretch")

            st.markdown(
                "#### 📋 Chi tiết thông tin trích xuất"
                if is_vi
                else "#### 📋 Extracted Trip Information"
            )
            if req_res["entities"]:
                tag_map = ENTITY_FRIENDLY_TAGS_VI if is_vi else ENTITY_FRIENDLY_TAGS_EN
                friendly_ents = [
                    {
                        ("Thông tin" if is_vi else "Category"): tag_map.get(e["type"], e["type"]),
                        ("Giá trị" if is_vi else "Extracted Value"): e["value"],
                        ("Độ tin cậy" if is_vi else "Confidence"): f"{e['confidence']*100:.0f}%",
                    }
                    for e in req_res["entities"]
                ]
                st.dataframe(pd.DataFrame(friendly_ents), width="stretch", hide_index=True)
            else:
                st.caption(
                    "Chưa tìm thấy thông tin chuyến đi cụ thể trong câu này."
                    if is_vi
                    else "No specific trip details found in this message."
                )

# ---------------------------------------------------------------------------
# TAB 3: Batch Review Insights
# ---------------------------------------------------------------------------

if active_page == "batch":
    st.subheader(
        "📊 Thống kê nhanh nhiều đánh giá cùng lúc"
        if is_vi
        else "📊 Multi-Review Summary Dashboard"
    )
    st.caption(
        "Nhập mỗi dòng một đánh giá (có thể trộn lẫn Tiếng Việt và Tiếng Anh) để xem điểm đánh giá tổng hợp."
        if is_vi
        else "Enter one review per line (Vietnamese, English, etc.) to benchmark overall satisfaction."
    )

    batch_text = st.text_area(
        "Danh sách đánh giá (mỗi dòng 1 đánh giá):" if is_vi else "Reviews (one per line):",
        value=BATCH_DEFAULT_REVIEWS,
        height=140,
    )

    if st.button(
        "📈 Phân tích tất cả" if is_vi else "📈 Analyze All Reviews",
        width="stretch",
    ):
        lines = [ln.strip() for ln in batch_text.splitlines() if ln.strip()]
        if not lines:
            st.warning("Vui lòng nhập ít nhất 1 đánh giá!" if is_vi else "Please enter at least one review!")
        else:
            sent_pipe = get_sentiment_model()
            rows = []
            with st.spinner("Đang tổng hợp kết quả..." if is_vi else "Analyzing reviews..."):
                for idx, ln in enumerate(lines, start=1):
                    r_out = analyze_review_with_translation(
                        ln,
                        sent_pipe,
                        enable_absa=False,
                        enable_topics=False,
                        use_translation=auto_translate,
                    )
                    s = r_out["sentiment"]
                    tr_b = r_out["translation"]
                    rows.append(
                        {
                            "#": idx,
                            ("Ngôn ngữ" if is_vi else "Language"): (
                                tr_b["detected_lang_name"] if tr_b["detected_lang"] != "unknown" else "-"
                            ),
                            ("Nội dung" if is_vi else "Review"): ln if len(ln) <= 90 else ln[:87] + "...",
                            ("Cảm xúc" if is_vi else "Sentiment"): s["label_vi"] if is_vi else s["label"],
                            ("Điểm (1-5)" if is_vi else "Stars (1-5)"): s["weighted_stars"],
                            ("Độ tin cậy" if is_vi else "Confidence"): f"{s['confidence']*100:.0f}%",
                            "_polarity": s["polarity"],
                        }
                    )
            df_batch = pd.DataFrame(rows)
            b1, b2, b3 = st.columns(3)
            b1.metric("Tổng số đánh giá" if is_vi else "Total Reviews", len(df_batch))
            star_col = "Điểm (1-5)" if is_vi else "Stars (1-5)"
            b2.metric("Điểm trung bình" if is_vi else "Average Score", f"{df_batch[star_col].mean():.2f} ⭐")
            pos_pct = (df_batch["_polarity"] == "Positive").mean() * 100
            b3.metric("Tỷ lệ tích cực" if is_vi else "Positive Rate", f"{pos_pct:.0f}%")
            st.dataframe(df_batch.drop(columns=["_polarity"]), width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# TAB 4: Bilingual Passage Translator (EN <-> VI with Direction Swap)
# ---------------------------------------------------------------------------

if active_page == "translate":
    st.subheader(
        "🌐 Dịch Đoạn văn Du lịch (Anh ↔ Việt)"
        if is_vi
        else "🌐 Travel Passage Translator (English ↔ Vietnamese)"
    )

    if "translator_direction" not in st.session_state:
        st.session_state["translator_direction"] = "Vietnamese → English"
    if "translator_input" not in st.session_state:
        st.session_state["translator_input"] = (
            "Xin chào! Tôi muốn đặt một phòng khách sạn hướng biển tại Đà Nẵng cho 2 người "
            "vào cuối tuần này, có bao gồm bữa sáng và xe đưa đón sân bay."
        )
    if "translator_last_output" not in st.session_state:
        st.session_state["translator_last_output"] = ""

    def _swap_translation_direction():
        current = st.session_state["translator_direction"]
        st.session_state["translator_direction"] = (
            "English → Vietnamese" if current == "Vietnamese → English" else "Vietnamese → English"
        )
        if st.session_state.get("translator_last_output"):
            st.session_state["translator_input"] = st.session_state["translator_last_output"]
            st.session_state["translator_last_output"] = ""

    dir_col, swap_col = st.columns([3, 1])
    with dir_col:
        selected_direction = st.radio(
            "Hướng dịch:" if is_vi else "Translation Direction:",
            options=list(SUPPORTED_DIRECTION_LABELS.keys()),
            key="translator_direction",
            horizontal=True,
        )
    with swap_col:
        st.markdown("<div style='height:24px;'></div>", unsafe_allow_html=True)
        st.button(
            "🔄 Đảo chiều" if is_vi else "🔄 Swap Direction",
            on_click=_swap_translation_direction,
            width="stretch",
        )

    src_code, dest_code = SUPPORTED_DIRECTION_LABELS[selected_direction]
    passage_input = st.text_area(
        f"Nhập đoạn văn cần dịch ({src_code.upper()} → {dest_code.upper()}):"
        if is_vi
        else f"Enter text to translate ({src_code.upper()} → {dest_code.upper()}):",
        key="translator_input",
        height=140,
    )

    if st.button(
        "🌐 Dịch ngay" if is_vi else "🌐 Translate",
        type="primary",
        width="stretch",
    ):
        if not passage_input.strip():
            st.warning("Vui lòng nhập nội dung cần dịch!" if is_vi else "Please enter text to translate!")
        else:
            t_tr = time.time()
            with st.spinner("Đang dịch..." if is_vi else "Translating..."):
                tr_res = translate_text(passage_input, src=src_code, dest=dest_code)
            elapsed_tr = time.time() - t_tr
            st.session_state["translator_last_output"] = tr_res["translated_text"]

            st.success(
                f"Hoàn tất ({elapsed_tr:.1f}s) — {tr_res['src_name']} → {tr_res['dest_name']}"
                if is_vi
                else f"Completed ({elapsed_tr:.1f}s) — {tr_res['src_name']} → {tr_res['dest_name']}"
            )

            out_c1, out_c2 = st.columns(2)
            with out_c1:
                st.markdown(f"**{'Văn bản gốc' if is_vi else 'Original'} ({tr_res['src'].upper()})**")
                st.text_area("source_preview", value=tr_res["original_text"], height=150, disabled=True, label_visibility="collapsed")
            with out_c2:
                st.markdown(f"**{'Bản dịch' if is_vi else 'Translation'} ({tr_res['dest'].upper()})**")
                st.text_area("dest_preview", value=tr_res["translated_text"], height=150, disabled=True, label_visibility="collapsed")

# ---------------------------------------------------------------------------
# TAB 5: Travel Package Booking & VNPAY Payment
# ---------------------------------------------------------------------------

if active_page == "payment":
    st.subheader(
        "💳 Đặt gói Du lịch & Thanh toán Trực tuyến"
        if is_vi
        else "💳 Travel Packages & Online Payment"
    )

    user_session = st.session_state["fb_user"]

    # --- Auth Gate: Only signed-in users can access checkout ---
    if not user_session:
        st.info(
            "🔒 Vui lòng đăng nhập tài khoản để đặt gói dịch vụ và theo dõi đơn hàng của bạn."
            if is_vi
            else "🔒 Please sign in to book travel packages and track your orders."
        )
        auth_mode = st.radio(
            "Tài khoản:" if is_vi else "Account:",
            options=["Đăng nhập", "Đăng ký"] if is_vi else ["Sign In", "Sign Up"],
            horizontal=True,
        )
        is_sign_in = auth_mode in ("Đăng nhập", "Sign In")
        with st.form("firebase_auth_form"):
            auth_email = st.text_input("Email", autocomplete="off")
            auth_password = st.text_input(
                ("Mật khẩu" if is_vi else "Password")
                if is_sign_in
                else ("Mật khẩu (tối thiểu 6 ký tự)" if is_vi else "Password (min 6 characters)"),
                type="password",
                autocomplete="off" if is_sign_in else "new-password",
            )
            submitted = st.form_submit_button(
                ("🔐 Đăng nhập" if is_vi else "🔐 Sign In")
                if is_sign_in
                else ("📝 Tạo tài khoản" if is_vi else "📝 Create Account"),
                type="primary",
                width="stretch",
            )
            if submitted:
                if not auth_email.strip() or len(auth_password) < 6:
                    st.error(
                        "Vui lòng nhập email hợp lệ và mật khẩu tối thiểu 6 ký tự."
                        if is_vi
                        else "Please enter a valid email and a password of at least 6 characters."
                    )
                else:
                    try:
                        if is_sign_in:
                            fb_user = firebase_sign_in(auth_email, auth_password)
                        else:
                            fb_user = firebase_sign_up(auth_email, auth_password)
                        sid = secrets.token_urlsafe(24)
                        session_store[sid] = {"user": fb_user, "expires_at": time.time() + 3600}
                        st.session_state["fb_user"] = fb_user
                        st.session_state["auth_sid"] = sid
                        st.rerun()
                    except Exception:
                        st.error(
                            "Email hoặc mật khẩu không đúng, hoặc tài khoản đã tồn tại. Vui lòng thử lại."
                            if is_vi
                            else "Invalid credentials or account already exists. Please try again."
                        )
    else:
        u_col1, u_col2 = st.columns([4, 1])
        with u_col1:
            st.success(
                f"👤 {'Xin chào' if is_vi else 'Welcome'}, **{user_session['email']}**"
            )
        with u_col2:
            if st.button("🚪 Đăng xuất" if is_vi else "🚪 Sign Out", width="stretch"):
                old_sid = st.session_state.pop("auth_sid", None)
                if old_sid:
                    session_store.pop(old_sid, None)
                st.session_state["fb_user"] = None
                st.session_state.pop("last_vnpay_checkout", None)
                st.query_params.clear()
                st.rerun()

        st.markdown("#### 1️⃣ Chọn gói dịch vụ du lịch" if is_vi else "#### 1️⃣ Choose a Travel Package")
        pkg_options = {
            f"{p['name_vi' if is_vi else 'name_en']} — {p['amount_vnd']:,} VND": p
            for p in TRAVEL_PACKAGES.values()
        }
        selected_pkg_label = st.selectbox(
            "Gói dịch vụ:" if is_vi else "Travel Package:",
            options=list(pkg_options.keys()),
        )
        selected_pkg = pkg_options[selected_pkg_label]
        st.caption(selected_pkg["description"])

        custom_amount = st.number_input(
            "Số tiền thanh toán (VND):" if is_vi else "Payment Amount (VND):",
            min_value=10000,
            max_value=500000000,
            value=int(selected_pkg["amount_vnd"]),
            step=10000,
        )

        if st.button(
            "🧾 Tạo đơn hàng & Thanh toán qua VNPAY"
            if is_vi
            else "🧾 Create Order & Pay with VNPAY",
            type="primary",
            width="stretch",
        ):
            sid = st.session_state.get("auth_sid")
            if not sid:
                sid = secrets.token_urlsafe(24)
                st.session_state["auth_sid"] = sid
            session_store[sid] = {"user": user_session, "expires_at": time.time() + 3600}

            headers = {"Authorization": f"Bearer {user_session['id_token']}"}
            payload = {
                "package_id": selected_pkg["id"],
                "package_name": selected_pkg["name_en"],
                "amount_vnd": int(custom_amount),
                "locale": "vn" if is_vi else "en",
                "return_url": f"{RETURN_BASE_URL}/?sid={sid}",
            }
            try:
                resp = requests.post(
                    f"{BACKEND_URL}/api/orders",
                    json=payload,
                    headers=headers,
                    timeout=15,
                )
                if resp.status_code == 200:
                    st.session_state["last_vnpay_checkout"] = resp.json()
                else:
                    st.error(
                        "Phiên đăng nhập đã hết hạn hoặc không thể tạo đơn hàng. Vui lòng đăng nhập lại."
                        if is_vi
                        else "Session expired or order could not be created. Please sign in again."
                    )
            except Exception:
                st.error(
                    "Hệ thống thanh toán đang tạm gián đoạn. Vui lòng thử lại sau ít phút."
                    if is_vi
                    else "Payment service is temporarily unavailable. Please try again shortly."
                )

        checkout_data = st.session_state.get("last_vnpay_checkout")
        if checkout_data:
            ord_info = checkout_data["order"]
            pay_url = checkout_data["payment_url"]
            btn_label = (
                "💳 Tiếp tục đến cổng thanh toán VNPAY"
                if is_vi
                else "💳 Proceed to VNPAY Payment"
            )
            with st.container(border=True):
                st.markdown(
                    f"**{'Đơn hàng đã sẵn sàng thanh toán' if is_vi else 'Your order is ready for checkout'}**\n"
                    f"- {'Mã đơn hàng' if is_vi else 'Order ID'}: `{ord_info['txn_ref']}`\n"
                    f"- {'Dịch vụ' if is_vi else 'Package'}: **{ord_info['package_name']}**\n"
                    f"- {'Tổng thanh toán' if is_vi else 'Total'}: **{ord_info['amount_vnd']:,} VND**"
                )
                with st.expander(
                    "💳 Sao chép nhanh thông tin thẻ thanh toán thử nghiệm trước khi chuyển trang"
                    if is_vi
                    else "💳 Copy Test Card Details Before Proceeding",
                    expanded=True,
                ):
                    tc1, tc2 = st.columns(2)
                    with tc1:
                        st.caption("✅ Thẻ thanh toán thành công (NCB)" if is_vi else "✅ Success Test Card (NCB)")
                        st.code("9704198526191432198", language=None)
                    with tc2:
                        st.caption("⚠️ Thẻ không đủ số dư (NCB)" if is_vi else "⚠️ Insufficient Balance Card (NCB)")
                        st.code("9704195798459170488", language=None)
                    st.caption(
                        "Chủ thẻ: **NGUYEN VAN A**  |  Ngày phát hành: **07/15**  |  Mã OTP: **123456**"
                        if is_vi
                        else "Cardholder: **NGUYEN VAN A**  |  Issue Date: **07/15**  |  OTP: **123456**"
                    )

                st.markdown(
                    f"""
                    <a href="{html.escape(pay_url, quote=True)}" target="_self"
                       style="display:block;width:100%;text-align:center;background:#ff4b4b;color:#ffffff;
                              padding:0.6rem 1rem;border-radius:0.5rem;text-decoration:none;font-weight:600;
                              margin-top:0.4rem;">
                        {html.escape(btn_label)}
                    </a>
                    """,
                    unsafe_allow_html=True,
                )

        st.divider()
        st.markdown("#### 2️⃣ Đơn hàng của bạn" if is_vi else "#### 2️⃣ Your Orders")
        act_c1, act_c2 = st.columns([1, 1])
        with act_c1:
            st.button("🔄 Cập nhật danh sách" if is_vi else "🔄 Refresh Orders", width="stretch")
        with act_c2:
            run_qdr = st.button(
                "🔍 Kiểm tra trạng thái thanh toán"
                if is_vi
                else "🔍 Verify Pending Payments",
                width="stretch",
            )

        try:
            ord_resp = requests.get(
                f"{BACKEND_URL}/api/orders",
                headers={"Authorization": f"Bearer {user_session['id_token']}"},
                timeout=10,
            )
            if ord_resp.status_code == 200:
                orders_list = ord_resp.json().get("orders", [])
                if run_qdr and orders_list:
                    pending_orders = [o for o in orders_list if o.get("status") == "pending"]
                    if not pending_orders:
                        st.info(
                            "Tất cả đơn hàng đã được cập nhật trạng thái."
                            if is_vi
                            else "All orders are already up to date."
                        )
                    else:
                        updated_count = 0
                        with st.spinner("Đang kiểm tra với cổng thanh toán..." if is_vi else "Checking payment status..."):
                            for po in pending_orders:
                                r_rec = requests.post(
                                    f"{BACKEND_URL}/api/orders/{po['txn_ref']}/reconcile",
                                    headers={"Authorization": f"Bearer {user_session['id_token']}"},
                                    timeout=15,
                                )
                                if r_rec.status_code == 200:
                                    rec_order = r_rec.json().get("order", {})
                                    if rec_order.get("status") != "pending":
                                        updated_count += 1
                        ord_resp = requests.get(
                            f"{BACKEND_URL}/api/orders",
                            headers={"Authorization": f"Bearer {user_session['id_token']}"},
                            timeout=10,
                        )
                        orders_list = ord_resp.json().get("orders", [])
                        if updated_count > 0:
                            st.success(
                                f"Đã cập nhật trạng thái cho {updated_count} đơn hàng!"
                                if is_vi
                                else f"Updated status for {updated_count} order(s)!"
                            )
                        else:
                            st.warning(
                                "Cổng thanh toán chưa xác nhận thay đổi trạng thái cho các đơn đang chờ."
                                if is_vi
                                else "The payment gateway has not confirmed status updates for pending orders yet."
                            )

                if orders_list:
                    display_rows = [
                        {
                            ("Mã đơn" if is_vi else "Order ID"): o.get("txn_ref", ""),
                            ("Gói dịch vụ" if is_vi else "Package"): o.get("package_name", ""),
                            ("Số tiền" if is_vi else "Amount"): f"{int(o.get('amount_vnd', 0)):,} VND",
                            ("Trạng thái" if is_vi else "Status"): format_order_status(o.get("status", ""), is_vi),
                            ("Ngân hàng" if is_vi else "Bank"): o.get("vnp_bank_code") or "—",
                            ("Cập nhật" if is_vi else "Updated"): str(o.get("updated_at", ""))[:19].replace("T", " "),
                        }
                        for o in orders_list
                    ]
                    st.dataframe(pd.DataFrame(display_rows), width="stretch", hide_index=True)
                else:
                    st.caption("Bạn chưa có đơn hàng nào." if is_vi else "You have no orders yet.")
            else:
                st.warning(
                    "Không thể tải danh sách đơn hàng. Vui lòng thử đăng nhập lại."
                    if is_vi
                    else "Unable to load orders. Please sign in again."
                )
        except Exception:
            st.caption(
                "Hệ thống đơn hàng đang tạm gián đoạn. Vui lòng thử lại sau."
                if is_vi
                else "Order service is currently unavailable. Please try again later."
            )
