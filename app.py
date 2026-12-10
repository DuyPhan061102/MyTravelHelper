
from __future__ import annotations

import html
import time
from typing import Dict, List

import altair as alt
import pandas as pd
import streamlit as st

from nlp_service import (
    analyze_request_with_translation,
    analyze_review_with_translation,
    load_ner_pipeline,
    load_sentiment_pipeline,
    load_zeroshot_pipeline,
)
from translation_service import SUPPORTED_DIRECTION_LABELS, translate_text

# ---------------------------------------------------------------------------
# Page Setup & Cached Resource Loaders
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="MyTravelHelper | AI Travel Assistant",
    page_icon="🌍",
    layout="wide",
)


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
# Sample Presets (Multilingual: Vietnamese, English, French/Spanish)
# ---------------------------------------------------------------------------

SAMPLE_REVIEWS: Dict[str, str] = {
    "🇻🇳 Khách sạn Đà Nẵng (Khen chê trái chiều - Mixed ABSA)": (
        "Phòng ốc rất sạch sẽ và rộng rãi, nhân viên lễ tân nhiệt tình hỗ trợ nhận phòng sớm, "
        "nhưng đồ ăn sáng quá dở và giá phòng hơi đắt so với mặt bằng chung."
    ),
    "🇬🇧 Resort & Hotel Review (Mixed Positive/Negative Aspects)": (
        "The hotel room was spotless and spacious with super friendly staff, "
        "but the breakfast buffet was terrible and the price was way too expensive."
    ),
    "🇻🇳 Đánh giá chuyến bay (Trễ chuyến & Dịch vụ)": (
        "Chuyến bay bị trễ hơn 3 tiếng ở sân bay làm lịch trình đảo lộn hết, "
        "chỗ ngồi khá chật nhưng bù lại tiếp viên hàng không phục vụ rất lịch sự."
    ),
    "🇬🇧 Positive Beach Resort Review (All-round Great Stay)": (
        "Amazing beachfront location just a 2-minute walk to the sea! The suite was super clean, "
        "the seafood dinner was delicious, and the room rate was very reasonable."
    ),
    "🇫🇷 Bonus Multilingual (French Hotel Review)": (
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


def render_highlighted_entities(text: str, entities: List[Dict]) -> str:
    """Render inline HTML badges for extracted entities."""
    if not entities:
        return f"<div style='padding:12px;border-radius:8px;background:#f8fafc;color:#1e293b;'>{html.escape(text)}</div>"

    # Keep non-overlapping spans in order
    clean_spans = []
    last_end = -1
    for ent in sorted(entities, key=lambda x: (x["start"], -(x["end"] - x["start"]))):
        if ent["start"] >= last_end:
            clean_spans.append(ent)
            last_end = ent["end"]

    parts: List[str] = []
    cursor = 0
    for ent in clean_spans:
        if ent["start"] > cursor:
            parts.append(html.escape(text[cursor:ent["start"]]))
        bg = ENTITY_COLORS.get(ent["type"], "#e2e8f0")
        span_txt = html.escape(text[ent["start"]:ent["end"]])
        etype = html.escape(ent["type"])
        parts.append(
            f"<mark style='background:{bg};color:#0f172a;padding:2px 7px;margin:0 2px;"
            f"border-radius:6px;font-weight:600;'>{span_txt} "
            f"<span style='font-size:0.72em;opacity:0.75;font-weight:700;'>[{etype}]</span></mark>"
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
# Sidebar Controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🌍 MyTravelHelper")
    st.caption("Multilingual Local Hugging Face NLP Travel Assistant")

    ui_lang = st.radio(
        "Ngôn ngữ giao diện / UI Language",
        options=["🇻🇳 Tiếng Việt", "🇬🇧 English"],
        index=0,
    )
    is_vi = ui_lang.startswith("🇻🇳")

    st.divider()
    auto_translate = st.checkbox(
        "🌐 Tự động dịch sang Tiếng Anh (Google Translate)"
        if is_vi
        else "🌐 Auto-translate input to English (Google Translate)",
        value=True,
    )
    topic_threshold = st.slider(
        "Ngưỡng phát hiện chủ đề (Topic Threshold)" if is_vi else "Topic Detection Threshold",
        min_value=0.30,
        max_value=0.85,
        value=0.50,
        step=0.05,
    )

# ---------------------------------------------------------------------------
# Main Header & Navigation Tabs
# ---------------------------------------------------------------------------

st.title("🌍 MyTravelHelper — Trợ lý Phân tích Du lịch Đa ngôn ngữ" if is_vi else "🌍 MyTravelHelper — Multilingual AI Travel Assistant")
st.markdown(
    "Ứng dụng trợ lý du lịch thông minh chạy **cục bộ 100% trên CPU** với các mô hình miễn phí từ **Hugging Face**, "
    "hỗ trợ phân tích đánh giá đa ngôn ngữ (**Tiếng Việt, Tiếng Anh, Pháp...**), bóc tách cảm xúc theo khía cạnh (ABSA), "
    "nhận diện chủ đề và hiểu yêu cầu đặt dịch vụ của du khách."
    if is_vi
    else "Smart travel assistant running **100% locally on CPU** with free **Hugging Face** models. "
    "Supports multilingual travel reviews (**Vietnamese, English, French...**), Aspect-Based Sentiment Analysis (ABSA), "
    "Topic Detection, and Intent + Entity Extraction."
)

tab_review, tab_request, tab_batch, tab_translate = st.tabs(
    [
        "📝 Phân tích Review (Sentiment, ABSA & Topics)" if is_vi else "📝 Review Analyzer (Sentiment, ABSA & Topics)",
        "🧭 Hiểu Yêu cầu Du khách (Intent & Entities)" if is_vi else "🧭 Request Assistant (Intent & Entities)",
        "📊 Phân tích Hàng loạt (Extended)" if is_vi else "📊 Batch Review Insights (Extended)",
        "🌐 Dịch thuật (Anh ↔ Việt)" if is_vi else "🌐 Translator (EN ↔ VI)",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: Travel Review Analyzer (Overall Sentiment + ABSA + Topics)
# ---------------------------------------------------------------------------

with tab_review:
    st.subheader(
        "Phân tích Cảm xúc, Khía cạnh (ABSA) & Chủ đề Review Du lịch"
        if is_vi
        else "Travel Review Sentiment, Aspect-Based Analysis (ABSA) & Topic Detection"
    )

    preset_choice = st.selectbox(
        "Chọn nhanh review mẫu (hoặc tự nhập bên dưới):" if is_vi else "Choose a sample review (or type your own below):",
        options=["-- Tự nhập văn bản / Custom Input --"] + list(SAMPLE_REVIEWS.keys()),
        index=1,
    )
    default_review = (
        SAMPLE_REVIEWS[preset_choice]
        if preset_choice in SAMPLE_REVIEWS
        else SAMPLE_REVIEWS["🇻🇳 Khách sạn Đà Nẵng (Khen chê trái chiều - Mixed ABSA)"]
    )

    review_input = st.text_area(
        "Nội dung đánh giá du lịch (Tiếng Việt / Tiếng Anh / Đa ngôn ngữ):"
        if is_vi
        else "Enter travel review text (Vietnamese / English / Multilingual):",
        value=default_review,
        height=115,
    )

    col_opt1, col_opt2 = st.columns([1, 1])
    with col_opt1:
        enable_absa = st.checkbox(
            "Bật phân tích cảm xúc theo khía cạnh (ABSA: giá, phòng, dịch vụ, đồ ăn...)"
            if is_vi
            else "Enable Aspect-Based Sentiment Analysis (ABSA: price, rooms, service, food...)",
            value=True,
        )
    with col_opt2:
        enable_topics = st.checkbox(
            "Bật phát hiện chủ đề được nhắc tới (Topic Detection)"
            if is_vi
            else "Enable Travel Topic Detection",
            value=True,
        )

    if st.button(
        "🔍 Phân tích Review ngay" if is_vi else "🔍 Analyze Travel Review",
        type="primary",
        width="stretch",
    ):
        if not review_input.strip():
            st.warning("Vui lòng nhập nội dung đánh giá!" if is_vi else "Please enter a review text!")
        else:
            t_start = time.time()
            with st.spinner(
                "Đang nạp model (lần đầu) và phân tích đánh giá trên CPU..."
                if is_vi
                else "Loading local models (first run) and analyzing review on CPU..."
            ):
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
                f"Hoàn tất phân tích trong {elapsed:.2f} giây!"
                if is_vi
                else f"Analysis completed in {elapsed:.2f} seconds!"
            )

            if tr_info.get("was_translated"):
                st.info(
                    f"🌐 **{'Ngôn ngữ phát hiện' if is_vi else 'Detected Language'}:** "
                    f"`{tr_info['detected_lang_name']} ({tr_info['detected_lang']})` → "
                    f"**{'Bản dịch trung gian (Google Translate)' if is_vi else 'Translated for NLP (Google Translate)'}:** "
                    f"{tr_info['nlp_text']}"
                )

            # --- Section A: Overall Sentiment ---
            st.markdown("#### 1️⃣ Cảm xúc tổng thể (Overall Sentiment)" if is_vi else "#### 1️⃣ Overall Sentiment")
            m1, m2, m3 = st.columns(3)
            stars_str = "⭐" * sent_result["stars"] + "☆" * (5 - sent_result["stars"])
            m1.metric(
                "Nhãn cảm xúc / Label",
                sent_result["label_vi"] if is_vi else sent_result["label"],
                sent_result["polarity"],
            )
            m2.metric(
                "Điểm quy đổi / Star Score",
                f"{sent_result['weighted_stars']} / 5.0",
                stars_str,
            )
            m3.metric(
                "Độ tin cậy / Confidence",
                f"{sent_result['confidence'] * 100:.1f}%",
            )

            dist_df = pd.DataFrame(sent_result["distribution"])
            dist_chart = (
                alt.Chart(dist_df)
                .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
                .encode(
                    x=alt.X("score:Q", title="Probability", scale=alt.Scale(domain=[0, 1])),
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
                    tooltip=["label", "label_vi", alt.Tooltip("score:Q", format=".2%")],
                )
                .properties(height=165)
            )
            st.altair_chart(dist_chart, width="stretch")

            # --- Section B: Aspect-Based Sentiment Analysis (ABSA) ---
            if enable_absa:
                st.markdown(
                    "#### 2️⃣ Phân tích cảm xúc theo khía cạnh (Aspect-Based Sentiment Analysis)"
                    if is_vi
                    else "#### 2️⃣ Aspect-Based Sentiment Analysis (ABSA)"
                )
                if not absa_results:
                    st.info(
                        "Không phát hiện khía cạnh cụ thể nào (phòng, giá, đồ ăn, dịch vụ, vị trí, vệ sinh) trong câu."
                        if is_vi
                        else "No specific travel aspects detected in this review."
                    )
                else:
                    cols = st.columns(min(3, len(absa_results)))
                    badge_styles = {
                        "Positive": ("🟢 Positive / Tích cực", "#dcfce7", "#166534"),
                        "Negative": ("🔴 Negative / Tiêu cực", "#fee2e2", "#991b1b"),
                        "Neutral": ("🟡 Neutral / Trung lập", "#fef9c3", "#854d0e"),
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
                                        {badge_txt} ({item['confidence']*100:.1f}%)
                                    </span>
                                    <div style="margin-top:9px;font-size:0.86rem;color:#475569;font-style:italic;">
                                        “{html.escape(item['evidence'])}”
                                    </div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

            # --- Section C: Topic Detection ---
            if enable_topics:
                st.markdown(
                    "#### 3️⃣ Chủ đề được nhắc tới trong Review (Detected Travel Topics)"
                    if is_vi
                    else "#### 3️⃣ Detected Travel Topics"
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
                        f"Không có chủ đề nào vượt ngưỡng {topic_threshold:.2f}."
                        if is_vi
                        else f"No topic exceeded the {topic_threshold:.2f} threshold."
                    )

                topic_df = pd.DataFrame(topic_results)
                topic_df["display_name"] = topic_df["topic_vi" if is_vi else "topic_en"]
                t_chart = (
                    alt.Chart(topic_df)
                    .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                    .encode(
                        x=alt.X("score:Q", title="NLI Entailment Score", scale=alt.Scale(domain=[0, 1])),
                        y=alt.Y("display_name:N", sort="-x", title=None),
                        color=alt.condition(
                            alt.datum.detected,
                            alt.value("#2563eb"),
                            alt.value("#cbd5e1"),
                        ),
                        tooltip=["topic_en", "topic_vi", alt.Tooltip("score:Q", format=".2%"), "detected"],
                    )
                    .properties(height=230)
                )
                st.altair_chart(t_chart, width="stretch")

# ---------------------------------------------------------------------------
# TAB 2: Smart Request Assistant (Intent Classification + Entity Extraction)
# ---------------------------------------------------------------------------

with tab_request:
    st.subheader(
        "Phân loại Ý định (Intent) & Trích xuất Thực thể (Entities) từ Yêu cầu Du khách"
        if is_vi
        else "Classify User Intents & Extract Travel Entities"
    )

    req_preset = st.selectbox(
        "Chọn câu yêu cầu mẫu (hoặc tự gõ yêu cầu của bạn):"
        if is_vi
        else "Choose a sample traveler request (or write your own):",
        options=["-- Tự nhập yêu cầu / Custom Input --"] + list(SAMPLE_REQUESTS.keys()),
        index=1,
    )
    default_req = (
        SAMPLE_REQUESTS[req_preset]
        if req_preset in SAMPLE_REQUESTS
        else SAMPLE_REQUESTS["🇻🇳 Đặt phòng khách sạn tại Đà Nẵng"]
    )

    request_input = st.text_area(
        "Nhập câu hỏi hoặc yêu cầu đặt dịch vụ du lịch:"
        if is_vi
        else "Enter traveler question or booking request:",
        value=default_req,
        height=100,
    )

    if st.button(
        "🧭 Phân tích Ý định & Trích xuất Thực thể" if is_vi else "🧭 Classify Intent & Extract Entities",
        type="primary",
        width="stretch",
    ):
        if not request_input.strip():
            st.warning("Vui lòng nhập yêu cầu!" if is_vi else "Please enter a request!")
        else:
            t_start = time.time()
            with st.spinner(
                "Đang phân loại ý định (Zero-Shot NLI) và trích xuất thực thể (Multilingual NER)..."
                if is_vi
                else "Running Zero-Shot Intent Classification & Multilingual NER..."
            ):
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
                f"Xử lý hoàn tất trong {elapsed:.2f} giây!"
                if is_vi
                else f"Processed in {elapsed:.2f} seconds!"
            )

            if tr_req.get("was_translated"):
                st.info(
                    f"🌐 **{'Ngôn ngữ phát hiện' if is_vi else 'Detected Language'}:** "
                    f"`{tr_req['detected_lang_name']} ({tr_req['detected_lang']})` → "
                    f"**{'Bản dịch trung gian (Google Translate)' if is_vi else 'Translated for Intent (Google Translate)'}:** "
                    f"{tr_req['nlp_text']}"
                )

            c1, c2 = st.columns([1.3, 1])
            with c1:
                st.markdown("#### 🎯 Ý định chính (Predicted Intent)" if is_vi else "#### 🎯 Predicted Intent")
                st.info(
                    f"**{top['icon']} {top['intent_vi'] if is_vi else top['intent_en']}** "
                    f"(`{top['code']}` — **{top['score']*100:.1f}%**)\n\n"
                    f"💡 **{'Hành động đề xuất' if is_vi else 'Suggested Assistant Action'}:** "
                    f"{top['suggested_action_vi'] if is_vi else top['suggested_action']}"
                )

                st.markdown(
                    "#### 🏷️ Văn bản đánh dấu thực thể (Highlighted Entities)"
                    if is_vi
                    else "#### 🏷️ Highlighted Entities in Request"
                )
                st.markdown(
                    render_highlighted_entities(request_input, req_res["entities"]),
                    unsafe_allow_html=True,
                )

            with c2:
                st.markdown("#### 📊 Xếp hạng các Ý định" if is_vi else "#### 📊 Intent Confidence Ranking")
                intent_df = pd.DataFrame(req_res["all_intents"])
                intent_df["name"] = intent_df["intent_vi" if is_vi else "intent_en"]
                ic = (
                    alt.Chart(intent_df)
                    .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                    .encode(
                        x=alt.X("score:Q", title="Confidence", scale=alt.Scale(domain=[0, 1])),
                        y=alt.Y("name:N", sort="-x", title=None),
                        color=alt.condition(
                            alt.datum.code == top["code"],
                            alt.value("#0d9488"),
                            alt.value("#cbd5e1"),
                        ),
                        tooltip=["code", "intent_en", "intent_vi", alt.Tooltip("score:Q", format=".2%")],
                    )
                    .properties(height=210)
                )
                st.altair_chart(ic, width="stretch")

            st.markdown(
                "#### 📋 Bảng chi tiết Thực thể trích xuất được (Extracted Entities Table)"
                if is_vi
                else "#### 📋 Extracted Entities Table"
            )
            if req_res["entities"]:
                ent_df = pd.DataFrame(req_res["entities"])[
                    ["type", "type_desc", "value", "source", "confidence"]
                ]
                st.dataframe(ent_df, width="stretch", hide_index=True)
            else:
                st.caption(
                    "Không tìm thấy thực thể định danh cụ thể trong câu này."
                    if is_vi
                    else "No named or structured travel entities found."
                )

# ---------------------------------------------------------------------------
# TAB 3: Extended Feature — Batch Multilingual Review Insights
# ---------------------------------------------------------------------------

with tab_batch:
    st.subheader(
        "📊 Phân tích Hàng loạt nhiều Review (Tính năng Mở rộng)"
        if is_vi
        else "📊 Batch Multilingual Review Dashboard (Extended Feature)"
    )
    st.caption(
        "Nhập mỗi dòng 1 đánh giá (có thể trộn lẫn Tiếng Việt và Tiếng Anh) để tổng hợp thống kê nhanh cho khách sạn / điểm đến."
        if is_vi
        else "Enter one review per line (can mix Vietnamese, English, etc.) for instant hotel/destination benchmarking."
    )

    batch_text = st.text_area(
        "Danh sách review (mỗi dòng 1 review):" if is_vi else "Reviews list (one review per line):",
        value=BATCH_DEFAULT_REVIEWS,
        height=140,
    )

    if st.button(
        "📈 Chạy Thống kê Hàng loạt" if is_vi else "📈 Run Batch Analysis",
        width="stretch",
    ):
        lines = [ln.strip() for ln in batch_text.splitlines() if ln.strip()]
        if not lines:
            st.warning("Vui lòng nhập ít nhất 1 dòng review!" if is_vi else "Please enter at least one review!")
        else:
            sent_pipe = get_sentiment_model()
            rows = []
            with st.spinner("Đang chấm điểm cảm xúc hàng loạt..." if is_vi else "Scoring batch reviews..."):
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
                            "Lang": tr_b["detected_lang"] if tr_b["detected_lang"] != "unknown" else "-",
                            "Review": ln if len(ln) <= 90 else ln[:87] + "...",
                            "Polarity": s["polarity"],
                            "Sentiment": s["label_vi"] if is_vi else s["label"],
                            "Stars (1-5)": s["weighted_stars"],
                            "Confidence": f"{s['confidence']*100:.1f}%",
                        }
                    )
            df_batch = pd.DataFrame(rows)
            b1, b2, b3 = st.columns(3)
            b1.metric("Tổng số Review / Total", len(df_batch))
            b2.metric("Điểm sao TB / Avg Stars", f"{df_batch['Stars (1-5)'].mean():.2f} ⭐")
            pos_pct = (df_batch["Polarity"] == "Positive").mean() * 100
            b3.metric("Tỷ lệ Tích cực / Positive %", f"{pos_pct:.0f}%")
            st.dataframe(df_batch, width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# TAB 4: Bilingual Passage Translator (English <-> Vietnamese with Swap)
# ---------------------------------------------------------------------------

with tab_translate:
    st.subheader(
        "🌐 Dịch Đoạn văn Du lịch (Anh ↔ Việt) với Tùy chọn Đảo chiều"
        if is_vi
        else "🌐 Travel Passage Translator (English ↔ Vietnamese) with Direction Swap"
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
            "Hướng dịch / Translation Direction:",
            options=list(SUPPORTED_DIRECTION_LABELS.keys()),
            key="translator_direction",
            horizontal=True,
        )
    with swap_col:
        st.markdown("<div style='height:24px;'></div>", unsafe_allow_html=True)
        st.button(
            "🔄 Đảo chiều (Swap)" if is_vi else "🔄 Swap Direction",
            on_click=_swap_translation_direction,
            width="stretch",
        )

    src_code, dest_code = SUPPORTED_DIRECTION_LABELS[selected_direction]
    passage_input = st.text_area(
        f"Nhập đoạn văn cần dịch ({src_code.upper()} → {dest_code.upper()}):"
        if is_vi
        else f"Enter passage to translate ({src_code.upper()} → {dest_code.upper()}):",
        key="translator_input",
        height=140,
    )

    if st.button(
        "🌐 Dịch ngay (Google Translate)" if is_vi else "🌐 Translate Passage",
        type="primary",
        width="stretch",
    ):
        if not passage_input.strip():
            st.warning("Vui lòng nhập nội dung cần dịch!" if is_vi else "Please enter text to translate!")
        else:
            t_tr = time.time()
            with st.spinner("Đang dịch qua Google Translate..." if is_vi else "Translating via Google Translate..."):
                tr_res = translate_text(passage_input, src=src_code, dest=dest_code)
            elapsed_tr = time.time() - t_tr
            st.session_state["translator_last_output"] = tr_res["translated_text"]

            st.success(
                f"Dịch hoàn tất trong {elapsed_tr:.2f} giây! "
                f"({tr_res['src_name']} `{tr_res['src']}` → {tr_res['dest_name']} `{tr_res['dest']}`)"
                if is_vi
                else f"Translated in {elapsed_tr:.2f}s! "
                f"({tr_res['src_name']} `{tr_res['src']}` → {tr_res['dest_name']} `{tr_res['dest']}`)"
            )

            out_c1, out_c2 = st.columns(2)
            with out_c1:
                st.markdown(f"**{'Văn bản gốc' if is_vi else 'Source Text'} ({tr_res['src'].upper()})**")
                st.text_area("source_preview", value=tr_res["original_text"], height=150, disabled=True, label_visibility="collapsed")
            with out_c2:
                st.markdown(f"**{'Kết quả dịch' if is_vi else 'Translated Text'} ({tr_res['dest'].upper()})**")
                st.text_area("dest_preview", value=tr_res["translated_text"], height=150, disabled=True, label_visibility="collapsed")

            if tr_res["is_translated"]:
                st.caption(
                    "✅ Đã xác nhận văn bản đầu ra đã được dịch (khác với văn bản gốc)."
                    if is_vi
                    else "✅ Verified: translated output differs from the original source text."
                )
