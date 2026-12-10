"""
Core Multilingual NLP Service for MyTravelHelper.

Uses free Hugging Face `transformers` pipelines running locally on CPU to provide:
1. Overall Multilingual Review Sentiment Analysis (5-level granularity)
2. Aspect-Based Sentiment Analysis - ABSA (price, service, rooms, food, location, cleanliness)
3. Travel Topic Detection (multi-label zero-shot classification)
4. User Request Intent Classification & Hybrid Entity Extraction (Neural NER + Travel Patterns)
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional

# Ensure reliable HTTPS downloads and clean logs on Windows & Cloud environments
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from huggingface_hub import HfApi
from transformers import pipeline

from translation_service import translate_for_nlp

# ---------------------------------------------------------------------------
# 1. Model Catalog & Metadata
# ---------------------------------------------------------------------------

SENTIMENT_MODEL_ID = "tabularisai/multilingual-sentiment-analysis"
ZEROSHOT_MODEL_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
NER_MODEL_ID = "Davlan/distilbert-base-multilingual-cased-ner-hrl"

MODEL_CATALOG: List[Dict[str, Any]] = [
    {
        "key": "sentiment",
        "model_id": SENTIMENT_MODEL_ID,
        "task": "text-classification (Sentiment Analysis)",
        "architecture": "DistilBERT Multilingual Cased (6 layers, ~135M params)",
        "languages": "23 languages including Vietnamese (vi), English (en), Chinese, Japanese, Korean, French, Spanish, German...",
        "size_mb": 516.2,
        "reasons": (
            "Lightweight distilled architecture optimized for fast CPU inference (~0.1s/review), "
            "explicitly trained on both Vietnamese and English reviews with 5-level sentiment granularity "
            "(Very Negative to Very Positive)."
        ),
    },
    {
        "key": "zeroshot",
        "model_id": ZEROSHOT_MODEL_ID,
        "task": "zero-shot-classification (NLI for Intent, Topics & ABSA)",
        "architecture": "mDeBERTa-v3-base (12 layers, ~278M params)",
        "languages": "100 languages (CC100 pretraining + XNLI fine-tuning across 15 languages including vi & en)",
        "size_mb": 531.8,
        "reasons": (
            "High cross-lingual Natural Language Inference accuracy on Vietnamese and English. "
            "One single shared model handles Intent Classification, Multi-label Topic Detection, "
            "and Aspect Disambiguation without loading multiple heavy task-specific models into RAM."
        ),
    },
    {
        "key": "ner",
        "model_id": NER_MODEL_ID,
        "task": "token-classification (Named Entity Recognition)",
        "architecture": "DistilBERT Multilingual Cased (6 layers, ~135M params)",
        "languages": "Multilingual (100+ languages shared subword vocabulary, strong on Latin/Vietnamese & English scripts)",
        "size_mb": 514.0,
        "reasons": (
            "24% smaller and nearly 2x faster on CPU than full mBERT/XLM-R NER models while accurately "
            "extracting Locations (LOC), Organizations/Airlines/Hotels (ORG), and Person names (PER)."
        ),
    },
]

# ---------------------------------------------------------------------------
# 2. Domain Taxonomies (Multilingual Travel Domain: EN + VI)
# ---------------------------------------------------------------------------

SENTIMENT_STARS: Dict[str, int] = {
    "Very Negative": 1,
    "Negative": 2,
    "Neutral": 3,
    "Positive": 4,
    "Very Positive": 5,
}

SENTIMENT_POLARITY: Dict[str, str] = {
    "Very Negative": "Negative",
    "Negative": "Negative",
    "Neutral": "Neutral",
    "Positive": "Positive",
    "Very Positive": "Positive",
}

SENTIMENT_VI_LABELS: Dict[str, str] = {
    "Very Negative": "Rất tiêu cực (1★)",
    "Negative": "Tiêu cực (2★)",
    "Neutral": "Trung lập (3★)",
    "Positive": "Tích cực (4★)",
    "Very Positive": "Rất tích cực (5★)",
}

# Aspect definitions for Aspect-Based Sentiment Analysis (ABSA)
ASPECT_DEFINITIONS: Dict[str, Dict[str, Any]] = {
    "rooms": {
        "nli_label": "hotel rooms, bed comfort, and room space",
        "display_en": "Rooms & Comfort",
        "display_vi": "Phòng ốc & Tiện nghi",
        "icon": "🛏️",
        "keywords": [
            "room", "rooms", "bed", "beds", "suite", "bathroom", "shower", "balcony",
            "spacious", "cramped", "mattress", "pillow", "air conditioning", "ac", "quiet", "noisy",
            "phòng", "giường", "nệm", "nhà tắm", "ban công", "rộng rãi", "chật", "cách âm", "ồn", "máy lạnh", "điều hòa",
            "chambre", "chambres", "lit", "calme", "spacieuse", "spacieux",
        ],
    },
    "service": {
        "nli_label": "staff attitude, reception, and customer service",
        "display_en": "Service & Staff",
        "display_vi": "Dịch vụ & Nhân viên",
        "icon": "🛎️",
        "keywords": [
            "service", "staff", "reception", "receptionist", "crew", "host", "manager", "waiter",
            "friendly", "helpful", "rude", "polite", "check-in", "check-out", "support", "attentive",
            "nhân viên", "lễ tân", "phục vụ", "dịch vụ", "nhiệt tình", "thân thiện", "thái độ", "hỗ trợ", "chuyên nghiệp", "thô lỗ",
            "personnel", "accueil", "équipage", "aimable", "serviable",
        ],
    },
    "food": {
        "nli_label": "food, breakfast, dining, and drinks",
        "display_en": "Food & Dining",
        "display_vi": "Ẩm thực & Bữa ăn",
        "icon": "🍽️",
        "keywords": [
            "food", "breakfast", "dinner", "lunch", "buffet", "meal", "snacks", "snack", "restaurant", "menu",
            "delicious", "tasty", "bland", "coffee", "drinks", "cuisine", "dish", "dishes",
            "đồ ăn", "thức ăn", "bữa sáng", "ăn sáng", "nhà hàng", "món", "ẩm thực", "ngon", "dở", "nhạt", "thực đơn", "cà phê",
            "petit-déjeuner", "petit déjeuner", "repas", "nourriture", "dîner", "déjeuner",
        ],
    },
    "price": {
        "nli_label": "price, cost, rates, and value for money",
        "display_en": "Price & Value",
        "display_vi": "Giá cả & Chi phí",
        "icon": "💰",
        "keywords": [
            "price", "prices", "cost", "expensive", "cheap", "affordable", "overpriced", "value",
            "money", "budget", "fee", "fees", "rate", "worth", "reasonable",
            "giá", "chi phí", "đắt", "mắc", "rẻ", "hợp lý", "đáng tiền", "phụ thu", "phí", "bình dân", "chặt chém",
            "prix", "cher", "chère", "coût", "tarif", "abordable",
        ],
    },
    "location": {
        "nli_label": "location, surroundings, view, and accessibility",
        "display_en": "Location & View",
        "display_vi": "Vị trí & Cảnh quan",
        "icon": "📍",
        "keywords": [
            "location", "view", "views", "beach", "center", "downtown", "central", "walk",
            "walking distance", "near", "close to", "scenery", "neighborhood", "convenient",
            "vị trí", "gần biển", "trung tâm", "cảnh", "view", "đi bộ", "thuận tiện", "xa", "hẻo lánh", "biển",
            "vue", "mer", "emplacement", "plage", "centre-ville",
        ],
    },
    "cleanliness": {
        "nli_label": "cleanliness, hygiene, and maintenance",
        "display_en": "Cleanliness",
        "display_vi": "Vệ sinh & Sạch sẽ",
        "icon": "✨",
        "keywords": [
            "clean", "cleanliness", "spotless", "dirty", "filthy", "stain", "smell", "odor",
            "tidy", "hygiene", "dust", "mold", "fresh",
            "sạch", "sạch sẽ", "bẩn", "dơ", "mùi", "hôi", "vệ sinh", "gọn gàng", "ẩm mốc", "thoáng mát",
            "propre", "propreté", "sale", "impeccable",
        ],
    },
}

# Travel Review Topics for Topic Detection (Advanced Task 3)
TRAVEL_TOPICS: Dict[str, Dict[str, str]] = {
    "accommodation or hotel rooms": {
        "en": "Accommodation & Rooms",
        "vi": "Lưu trú & Phòng ốc",
        "icon": "🏨",
    },
    "food, breakfast, snacks, or meals": {
        "en": "Food & Dining",
        "vi": "Ẩm thực & Bữa ăn",
        "icon": "🍜",
    },
    "staff or customer service": {
        "en": "Customer Service & Staff",
        "vi": "Dịch vụ & Nhân viên",
        "icon": "🤝",
    },
    "price or cost": {
        "en": "Pricing & Value",
        "vi": "Giá cả & Đáng tiền",
        "icon": "💵",
    },
    "scenic views or beach": {
        "en": "Location & Sightseeing",
        "vi": "Vị trí & Tham quan",
        "icon": "🗺️",
    },
    "flights or airport delays": {
        "en": "Flights & Transportation",
        "vi": "Chuyến bay & Di chuyển",
        "icon": "✈️",
    },
    "cleanliness or hygiene": {
        "en": "Cleanliness & Hygiene",
        "vi": "Vệ sinh & Sạch sẽ",
        "icon": "🧼",
    },
    "swimming pool or wifi": {
        "en": "Facilities & Amenities",
        "vi": "Tiện ích (Hồ bơi, Spa, Wifi)",
        "icon": "🏊",
    },
}

# User Request Intents for Intent Classification (Advanced Task 2)
USER_INTENTS: Dict[str, Dict[str, str]] = {
    "booking a hotel or place to stay": {
        "code": "BOOK_HOTEL",
        "en": "Book Hotel / Accommodation",
        "vi": "Đặt phòng khách sạn / Lưu trú",
        "icon": "🏨",
        "suggested_action": "Search available hotels matching destination, check-in dates, guest count, and budget.",
        "suggested_action_vi": "Tìm kiếm khách sạn trống theo điểm đến, ngày nhận phòng, số khách và ngân sách.",
    },
    "booking a flight or transportation ticket": {
        "code": "BOOK_TRANSPORT",
        "en": "Book Flight / Transportation",
        "vi": "Đặt vé máy bay / Phương tiện",
        "icon": "✈️",
        "suggested_action": "Query flight/train schedules between origin and destination for the requested travel date.",
        "suggested_action_vi": "Tra cứu lịch bay / tàu xe giữa điểm đi và điểm đến theo ngày khởi hành.",
    },
    "planning a sightseeing itinerary or trip": {
        "code": "PLAN_ITINERARY",
        "en": "Plan Itinerary & Sightseeing",
        "vi": "Gợi ý lịch trình & Điểm tham quan",
        "icon": "🧭",
        "suggested_action": "Generate a day-by-day sightseeing itinerary tailored to duration and traveler interests.",
        "suggested_action_vi": "Gợi ý lịch trình tham quan chi tiết từng ngày phù hợp thời lượng chuyến đi.",
    },
    "finding restaurants or local food": {
        "code": "FIND_DINING",
        "en": "Find Restaurants & Local Food",
        "vi": "Tìm quán ăn & Đặc sản địa phương",
        "icon": "🍲",
        "suggested_action": "Recommend top-rated local restaurants and signature dishes in the target area.",
        "suggested_action_vi": "Đề xuất nhà hàng uy tín và món ăn đặc sản tại khu vực yêu cầu.",
    },
    "asking about visa rules, weather, or travel documents": {
        "code": "CHECK_TRAVEL_INFO",
        "en": "Check Weather, Visa & Travel Info",
        "vi": "Tra cứu Thời tiết, Visa & Thủ tục",
        "icon": "🛂",
        "suggested_action": "Provide visa regulations, seasonal weather forecast, and entry checklist for the destination.",
        "suggested_action_vi": "Cung cấp thông tin thị thực (visa), dự báo thời tiết và giấy tờ cần chuẩn bị.",
    },
    "canceling or changing an existing booking": {
        "code": "MODIFY_CANCEL_BOOKING",
        "en": "Modify or Cancel Reservation",
        "vi": "Đổi lịch / Hủy đặt chỗ & Hoàn tiền",
        "icon": "🔄",
        "suggested_action": "Retrieve booking reference, verify cancellation policy, and process modification/refund.",
        "suggested_action_vi": "Kiểm tra mã đặt chỗ, chính sách hoàn hủy và hỗ trợ thay đổi lịch trình.",
    },
}


# ---------------------------------------------------------------------------
# 3. Hugging Face Hub Discovery & Pipeline Loaders
# ---------------------------------------------------------------------------

def discover_models_on_hub(
    pipeline_tag: str,
    search: Optional[str] = None,
    limit: int = 5,
) -> List[Dict[str, Any]]:
    """Query Hugging Face Hub API to find free models by task and keyword."""
    api = HfApi()
    models = api.list_models(
        pipeline_tag=pipeline_tag,
        search=search,
        sort="downloads",
        limit=limit,
    )
    results: List[Dict[str, Any]] = []
    for m in models:
        results.append(
            {
                "model_id": m.id,
                "pipeline_tag": m.pipeline_tag,
                "downloads": getattr(m, "downloads", 0),
                "likes": getattr(m, "likes", 0),
            }
        )
    return results


def load_sentiment_pipeline():
    """Load local CPU multilingual sentiment classification pipeline."""
    return pipeline(
        "text-classification",
        model=SENTIMENT_MODEL_ID,
        device=-1,
        model_kwargs={"low_cpu_mem_usage": True},
    )


def load_zeroshot_pipeline():
    """Load local CPU multilingual zero-shot classification pipeline."""
    return pipeline(
        "zero-shot-classification",
        model=ZEROSHOT_MODEL_ID,
        device=-1,
        model_kwargs={"low_cpu_mem_usage": True},
    )


def load_ner_pipeline():
    """Load local CPU multilingual Named Entity Recognition pipeline."""
    return pipeline(
        "token-classification",
        model=NER_MODEL_ID,
        aggregation_strategy="simple",
        device=-1,
        model_kwargs={"low_cpu_mem_usage": True},
    )


# ---------------------------------------------------------------------------
# 4. Core & Advanced Analysis Functions
# ---------------------------------------------------------------------------

def analyze_sentiment(text: str, sent_pipe) -> Dict[str, Any]:
    """Analyze overall multilingual review sentiment (5 levels + polarity + stars)."""
    cleaned = text.strip()
    if not cleaned:
        return {}

    raw_scores = sent_pipe(cleaned[:1500], top_k=None)
    # Handle nested list output across transformers versions
    if isinstance(raw_scores, list) and raw_scores and isinstance(raw_scores[0], list):
        raw_scores = raw_scores[0]

    sorted_scores = sorted(raw_scores, key=lambda x: float(x["score"]), reverse=True)
    best = sorted_scores[0]
    label = best["label"]
    confidence = float(best["score"])

    # Compute weighted expected star rating (1.0 - 5.0)
    weighted_stars = sum(
        SENTIMENT_STARS.get(item["label"], 3) * float(item["score"])
        for item in sorted_scores
    )

    return {
        "label": label,
        "label_vi": SENTIMENT_VI_LABELS.get(label, label),
        "polarity": SENTIMENT_POLARITY.get(label, "Neutral"),
        "stars": SENTIMENT_STARS.get(label, 3),
        "weighted_stars": round(weighted_stars, 2),
        "confidence": round(confidence, 4),
        "distribution": [
            {
                "label": item["label"],
                "label_vi": SENTIMENT_VI_LABELS.get(item["label"], item["label"]),
                "stars": SENTIMENT_STARS.get(item["label"], 3),
                "score": round(float(item["score"]), 4),
            }
            for item in sorted(
                sorted_scores,
                key=lambda x: SENTIMENT_STARS.get(x["label"], 3),
            )
        ],
    }


def split_into_clauses(text: str) -> List[str]:
    """Split a multilingual review into semantic clauses at punctuation and conjunctions."""
    pattern = (
        r"(?:[.!?;:\n]+)"
        r"|(?:\s*,\s*(?:nhưng|tuy nhiên|mặc dù|dù vậy|bù lại|ngược lại|mà|còn|và|but|however|although|though|yet|whereas|while|and|mais|cependant|pourtant|et)\b\s*)"
        r"|(?:\s+\b(?:nhưng|tuy nhiên|bù lại|ngược lại|but|however|although|though|yet|whereas|mais|cependant|pourtant)\b\s+)"
        r"|(?:\s+\b(?:và|and|et)\b\s+(?=(?:the\s+|le\s+|la\s+|les\s+|giá|đồ ăn|thức ăn|bữa|nhân viên|lễ tân|dịch vụ|phòng|vị trí|vệ sinh|view|price|food|breakfast|staff|service|room|location|clean|prix|petit|chambre|personnel|vue|propre)))"
        r"|(?:\s*,\s+)"
    )
    parts = [p.strip(" ,.-;") for p in re.split(pattern, text, flags=re.IGNORECASE) if p and p.strip(" ,.-;")]
    return [p for p in parts if len(p) >= 3]


def _contains_keyword(clause_lower: str, keyword: str, aspect_key: str) -> bool:
    # Prevent compound price phrases ("giá phòng", "room price", "room rate") from matching 'rooms'
    if aspect_key == "rooms":
        clause_lower = re.sub(r"\b(?:giá\s+phòng|chi\s+phí\s+phòng|tiền\s+phòng|room\s+price|room\s+rate|room\s+cost)\b", "", clause_lower)
    pattern = r"(?<!\w)" + re.escape(keyword.lower()) + r"(?!\w)"
    return bool(re.search(pattern, clause_lower))


def analyze_aspects(
    text: str,
    sent_pipe,
    zs_pipe,
    threshold: float = 0.78,
) -> List[Dict[str, Any]]:
    """
    Perform Multilingual Aspect-Based Sentiment Analysis (ABSA).

    Combines clause segmentation, multilingual aspect grounding, and targeted NLI polarity
    scoring on matched clauses so mixed reviews (e.g., great rooms & staff but bad food & high price)
    receive accurate polarity per aspect without hallucinating unmentioned aspects.
    """
    cleaned = text.strip()
    if not cleaned:
        return []

    clauses = split_into_clauses(cleaned)
    if not clauses:
        clauses = [cleaned]

    # Step 1: Match clauses to aspects via multilingual lexicon
    aspect_matched_clauses: Dict[str, List[str]] = {k: [] for k in ASPECT_DEFINITIONS}
    any_lexicon_match = False

    for clause in clauses:
        c_low = clause.lower()
        for key, meta in ASPECT_DEFINITIONS.items():
            if any(_contains_keyword(c_low, kw, key) for kw in meta["keywords"]):
                aspect_matched_clauses[key].append(clause)
                any_lexicon_match = True

    # Step 2: Fallback Zero-Shot aspect presence check only if no explicit keywords matched
    aspect_nli_scores: Dict[str, float] = {}
    if not any_lexicon_match:
        nli_to_key = {meta["nli_label"]: key for key, meta in ASPECT_DEFINITIONS.items()}
        zs_presence = zs_pipe(
            cleaned[:1500],
            candidate_labels=list(nli_to_key.keys()),
            multi_label=True,
            batch_size=8,
        )
        aspect_nli_scores = {
            nli_to_key[lbl]: float(scr)
            for lbl, scr in zip(zs_presence["labels"], zs_presence["scores"])
        }

    # Step 3: Evaluate aspect-specific polarity using cross-lingual NLI on the short matched evidence
    results: List[Dict[str, Any]] = []
    for key, meta in ASPECT_DEFINITIONS.items():
        matched = aspect_matched_clauses[key]
        nli_score = aspect_nli_scores.get(key, 0.0)

        is_mentioned = bool(matched) or (nli_score >= threshold)
        if not is_mentioned:
            continue

        evidence_text = " ; ".join(matched) if matched else (cleaned if len(cleaned) <= 160 else cleaned[:157] + "...")
        aspect_focus = meta["display_en"].lower()

        zs_pol = zs_pipe(
            evidence_text,
            candidate_labels=[
                f"positive about {aspect_focus}",
                f"negative about {aspect_focus}",
                f"neutral or average about {aspect_focus}",
            ],
            hypothesis_template="This comment is {}.",
            multi_label=False,
            batch_size=4,
        )
        top_pol = zs_pol["labels"][0]
        confidence = float(zs_pol["scores"][0])

        if top_pol.startswith("positive"):
            polarity = "Positive"
            detail_label = "Very Positive" if confidence >= 0.85 else "Positive"
        elif top_pol.startswith("negative"):
            polarity = "Negative"
            detail_label = "Very Negative" if confidence >= 0.85 else "Negative"
        else:
            polarity = "Neutral"
            detail_label = "Neutral"

        results.append(
            {
                "aspect_key": key,
                "icon": meta["icon"],
                "aspect_en": meta["display_en"],
                "aspect_vi": meta["display_vi"],
                "polarity": polarity,
                "detail_label": detail_label,
                "confidence": round(confidence, 4),
                "relevance_score": round(0.95 if matched else nli_score, 4),
                "evidence": evidence_text,
            }
        )

    return results


def detect_topics(
    text: str,
    zs_pipe,
    threshold: float = 0.50,
) -> List[Dict[str, Any]]:
    """Detect all travel topics mentioned in a review using multi-label zero-shot NLI."""
    cleaned = text.strip()
    if not cleaned:
        return []

    candidate_labels = list(TRAVEL_TOPICS.keys())
    zs_out = zs_pipe(
        cleaned[:1500],
        candidate_labels=candidate_labels,
        hypothesis_template="This text mentions {}.",
        multi_label=True,
        batch_size=8,
    )

    topics_out: List[Dict[str, Any]] = []
    for lbl, score in zip(zs_out["labels"], zs_out["scores"]):
        meta = TRAVEL_TOPICS[lbl]
        s_val = round(float(score), 4)
        topics_out.append(
            {
                "topic_key": lbl,
                "icon": meta["icon"],
                "topic_en": meta["en"],
                "topic_vi": meta["vi"],
                "score": s_val,
                "detected": s_val >= threshold,
            }
        )
    return topics_out


# ---------------------------------------------------------------------------
# 5. Intent Classification & Hybrid Entity Extraction (Advanced Task 2)
# ---------------------------------------------------------------------------

TRAVEL_REGEX_PATTERNS = [
    (
        "BUDGET",
        "Budget / Price (Ngân sách)",
        re.compile(
            r"(?:dưới\s+|khoảng\s+|tầm\s+|under\s+|around\s+|budget\s+)?"
            r"(?:"
            r"\$\s?\d[\d,.]*(?:\s?(?:usd|k))?"
            r"|\d[\d,.]*\s?(?:triệu|tr|nghìn|ngàn|k\b|vnd|đồng|usd|eur|euro|dollars?)"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "DURATION",
        "Duration (Thời lượng)",
        re.compile(
            r"\b(?:\d+[-\s]*(?:ngày|days?)(?:\s+\d+[-\s]*(?:đêm|nights?))?|\d+[-\s]*(?:đêm|tuần|nights?|weeks?))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "DATE_TIME",
        "Date / Time (Thời gian)",
        re.compile(
            r"(?:"
            r"\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b"
            r"|\b(?:ngày mai|hôm nay|cuối tuần này|cuối tuần sau|tuần sau|tháng sau|thứ\s+(?:hai|ba|tư|năm|sáu|bảy)|chủ nhật)(?:\s+tuần\s+(?:này|sau|tới))?"
            r"|\b(?:tomorrow|tonight|this weekend|next weekend|next\s+(?:week|month|monday|tuesday|wednesday|thursday|friday|saturday|sunday))"
            r"|\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?"
            r"|\btháng\s+\d{1,2}(?:\s+năm\s+\d{4})?"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "HOTEL_RATING",
        "Hotel Rating (Hạng sao khách sạn)",
        re.compile(
            r"\b\d+[-\s]*(?:sao|stars?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "PARTY_SIZE",
        "Guests / Rooms (Số khách / Số phòng)",
        re.compile(
            r"\b(?:\d+\s*(?:người(?:\s+lớn)?|khách|trẻ em|phòng|adults?|guests?|people|persons?|kids?|children|rooms?)|family of \d+)\b",
            re.IGNORECASE,
        ),
    ),
]

NER_TYPE_LABELS: Dict[str, str] = {
    "LOC": "Location (Địa điểm)",
    "ORG": "Organization / Brand (Tổ chức / Hãng)",
    "PER": "Person (Tên hành khách)",
    "DATE": "Date (Ngày tháng)",
}


def _merge_adjacent_ner_spans(raw_entities: List[Dict[str, Any]], text: str) -> List[Dict[str, Any]]:
    """Merge fragmented subword tokens from multilingual NER into clean surface phrases."""
    if not raw_entities:
        return []

    merged: List[Dict[str, Any]] = []
    for ent in raw_entities:
        group = ent.get("entity_group") or ent.get("entity", "")
        start = int(ent.get("start", 0))
        end = int(ent.get("end", 0))
        score = float(ent.get("score", 0.0))

        if merged:
            prev = merged[-1]
            gap = text[prev["end"]:start]
            # Merge if contiguous subwords or separated by a single space with same entity type
            if prev["entity_group"] == group and (start <= prev["end"] or gap == " "):
                prev["end"] = max(prev["end"], end)
                prev["word"] = text[prev["start"]:prev["end"]].strip()
                prev["score"] = (prev["score"] + score) / 2.0
                continue

        merged.append(
            {
                "entity_group": group,
                "word": text[start:end].strip() or ent.get("word", "").strip(),
                "start": start,
                "end": end,
                "score": score,
            }
        )
    return [m for m in merged if len(m["word"]) >= 2 and m["score"] >= 0.45]


def extract_entities(text: str, ner_pipe) -> List[Dict[str, Any]]:
    """Extract both neural Named Entities (LOC, ORG, PER) and structured travel attributes."""
    cleaned = text.strip()
    if not cleaned:
        return []

    raw_ner = ner_pipe(cleaned)
    merged_ner = _merge_adjacent_ner_spans(raw_ner, cleaned)

    entities: List[Dict[str, Any]] = []
    occupied_spans: List[tuple[int, int]] = []

    for item in merged_ner:
        etype = item["entity_group"]
        entities.append(
            {
                "type": etype,
                "type_desc": NER_TYPE_LABELS.get(etype, etype),
                "value": item["word"],
                "confidence": round(float(item["score"]), 4),
                "source": "Transformer NER",
                "start": item["start"],
                "end": item["end"],
            }
        )
        occupied_spans.append((item["start"], item["end"]))

    for rtype, rdesc, regex in TRAVEL_REGEX_PATTERNS:
        for match in regex.finditer(cleaned):
            s, e = match.span()
            # Avoid exact duplicate overlap with existing spans
            if any(not (e <= os_ or s >= oe) and rtype == "DATE_TIME" for os_, oe in occupied_spans):
                continue
            val = match.group(0).strip(" .,;!?")
            if val:
                entities.append(
                    {
                        "type": rtype,
                        "type_desc": rdesc,
                        "value": val,
                        "confidence": 1.0,
                        "source": "Travel Pattern",
                        "start": s,
                        "end": e,
                    }
                )
                occupied_spans.append((s, e))

    entities.sort(key=lambda x: x["start"])
    return entities


def classify_intent_and_entities(
    text: str,
    zs_pipe,
    ner_pipe,
) -> Dict[str, Any]:
    """Classify the user's primary travel intent and extract all travel entities."""
    cleaned = text.strip()
    if not cleaned:
        return {}

    intent_labels = list(USER_INTENTS.keys())
    zs_res = zs_pipe(
        cleaned[:1500],
        candidate_labels=intent_labels,
        multi_label=False,
        batch_size=8,
    )

    ranked_intents: List[Dict[str, Any]] = []
    for lbl, scr in zip(zs_res["labels"], zs_res["scores"]):
        meta = USER_INTENTS[lbl]
        ranked_intents.append(
            {
                "code": meta["code"],
                "icon": meta["icon"],
                "intent_en": meta["en"],
                "intent_vi": meta["vi"],
                "score": round(float(scr), 4),
                "suggested_action": meta["suggested_action"],
                "suggested_action_vi": meta["suggested_action_vi"],
            }
        )

    entities = extract_entities(cleaned, ner_pipe)

    return {
        "top_intent": ranked_intents[0],
        "all_intents": ranked_intents,
        "entities": entities,
    }


def analyze_review_with_translation(
    text: str,
    sent_pipe,
    zs_pipe=None,
    topic_threshold: float = 0.50,
    enable_absa: bool = True,
    enable_topics: bool = True,
    use_translation: bool = True,
) -> Dict[str, Any]:
    """
    Analyze a travel review (overall sentiment, ABSA, and topics) with optional
    Google Translate preprocessing for non-English (e.g., Vietnamese) inputs.
    """
    cleaned = text.strip()
    if not cleaned:
        return {}

    if use_translation:
        tr_info = translate_for_nlp(cleaned, target_lang="en")
    else:
        tr_info = {
            "original_text": cleaned,
            "nlp_text": cleaned,
            "detected_lang": "unknown",
            "detected_lang_name": "Direct Multilingual",
            "was_translated": False,
            "error": None,
        }

    target_text = tr_info["nlp_text"]
    sentiment = analyze_sentiment(target_text, sent_pipe)
    aspects = analyze_aspects(target_text, sent_pipe, zs_pipe) if (enable_absa and zs_pipe is not None) else []
    topics = (
        detect_topics(target_text, zs_pipe, threshold=topic_threshold)
        if (enable_topics and zs_pipe is not None)
        else []
    )

    return {
        "translation": tr_info,
        "sentiment": sentiment,
        "aspects": aspects,
        "topics": topics,
    }


def analyze_request_with_translation(
    text: str,
    zs_pipe,
    ner_pipe,
    use_translation: bool = True,
) -> Dict[str, Any]:
    """
    Classify traveler intent (using translated English text when applicable) and
    extract entities from the original request so native names and slots stay intact.
    """
    cleaned = text.strip()
    if not cleaned:
        return {}

    if use_translation:
        tr_info = translate_for_nlp(cleaned, target_lang="en")
    else:
        tr_info = {
            "original_text": cleaned,
            "nlp_text": cleaned,
            "detected_lang": "unknown",
            "detected_lang_name": "Direct Multilingual",
            "was_translated": False,
            "error": None,
        }

    intent_out = classify_intent_and_entities(tr_info["nlp_text"], zs_pipe, ner_pipe)
    # Extract entities on the original text so highlighted spans & Vietnamese names/currency match input
    entities_original = extract_entities(cleaned, ner_pipe)

    return {
        "translation": tr_info,
        "top_intent": intent_out["top_intent"],
        "all_intents": intent_out["all_intents"],
        "entities": entities_original,
    }
