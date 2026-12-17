"""
VNPAY Sandbox Payment Gateway Service (v2.1.0).

Handles:
- Vietnamese-without-diacritics sanitization for `vnp_OrderInfo`
- GMT+7 timestamp formatting (`yyyyMMddHHmmss`) for `vnp_CreateDate` / `vnp_ExpireDate`
- HMAC-SHA512 request signing & signature verification (constant-time comparison)
- Building signed VNPAY Sandbox payment URLs
- Optional QueryDR transaction reconciliation
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import unicodedata
import urllib.parse
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Mapping, Optional

import requests
from dotenv import load_dotenv

load_dotenv()

VN_TZ = timezone(timedelta(hours=7))

VNP_RESPONSE_MESSAGES: Dict[str, str] = {
    "00": "Transaction successful (Giao dịch thành công)",
    "07": "Suspicious transaction / deducted with fraud alert (Trừ tiền thành công, giao dịch bị nghi ngờ)",
    "09": "Card/Account not registered for Internet Banking (Chưa đăng ký Internet Banking)",
    "10": "Invalid card/account verification > 3 times (Xác thực thông tin thẻ sai quá 3 lần)",
    "11": "Payment timeout expired (Đã hết hạn chờ thanh toán)",
    "12": "Card/Account is locked (Thẻ/Tài khoản bị khóa)",
    "13": "Incorrect OTP password (Nhập sai mật khẩu xác thực giao dịch OTP)",
    "24": "Customer canceled the transaction (Khách hàng hủy giao dịch)",
    "51": "Insufficient account balance (Tài khoản không đủ số dư)",
    "65": "Daily transaction limit exceeded (Vượt quá hạn mức giao dịch trong ngày)",
    "75": "Issuing bank is under maintenance (Ngân hàng thanh toán đang bảo trì)",
    "79": "Incorrect payment password too many times (Nhập sai mật khẩu thanh toán quá số lần quy định)",
    "99": "Other error (Lỗi không xác định)",
}

TRAVEL_PACKAGES: Dict[str, Dict[str, Any]] = {
    "danang_3d2n": {
        "id": "danang_3d2n",
        "name_en": "Da Nang Beachfront Escape (3D2N)",
        "name_vi": "Gói nghỉ dưỡng biển Đà Nẵng (3N2Đ)",
        "amount_vnd": 2500000,
        "description": "4-star ocean-view room, airport shuttle, and daily buffet breakfast for 2 guests.",
    },
    "phuquoc_resort": {
        "id": "phuquoc_resort",
        "name_en": "Phu Quoc Island Resort Package (4D3N)",
        "name_vi": "Combo Resort Đảo Ngọc Phú Quốc (4N3Đ)",
        "amount_vnd": 4200000,
        "description": "Beachfront villa stay, sunset cruise, and island snorkeling tour.",
    },
    "pro_assistant": {
        "id": "pro_assistant",
        "name_en": "MyTravelHelper Pro AI Assistant (1 Year)",
        "name_vi": "Gói Trợ lý Du lịch MyTravelHelper Pro (1 năm)",
        "amount_vnd": 199000,
        "description": "Unlimited multilingual review analytics, itinerary builder, and priority support.",
    },
}


def get_vnpay_config() -> Dict[str, str]:
    """Read VNPAY configuration strictly from environment variables (.env)."""
    load_dotenv(override=True)
    tmn_code = os.getenv("VNP_TMN_CODE", "").strip()
    hash_secret = os.getenv("VNP_HASH_SECRET", "").strip()
    vnp_url = os.getenv("VNP_URL", "https://sandbox.vnpayment.vn/paymentv2/vpcpay.html").strip()
    return_url = os.getenv("VNP_RETURN_URL", "http://localhost:8501").strip()
    api_url = os.getenv(
        "VNP_API_URL", "https://sandbox.vnpayment.vn/merchant_webapi/api/transaction"
    ).strip()

    if not tmn_code or not hash_secret:
        raise ValueError(
            "Missing VNP_TMN_CODE or VNP_HASH_SECRET in environment variables (.env)."
        )

    return {
        "tmn_code": tmn_code,
        "hash_secret": hash_secret,
        "vnp_url": vnp_url,
        "return_url": return_url,
        "api_url": api_url,
    }


def sanitize_order_info(text: str) -> str:
    """Convert Vietnamese text to ASCII without diacritics and strip special chars for vnp_OrderInfo."""
    normalized = text.replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFKD", normalized)
    ascii_only = normalized.encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"[^A-Za-z0-9\s]", " ", ascii_only)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:255] or "Thanh toan don hang MyTravelHelper"


def generate_txn_ref(prefix: str = "MTH") -> str:
    """Generate a unique alphanumeric transaction reference (vnp_TxnRef)."""
    ts = datetime.now(VN_TZ).strftime("%Y%m%d%H%M%S")
    suffix = uuid.uuid4().hex[:6].upper()
    return f"{prefix}{ts}{suffix}"


def _build_sorted_query_string(params: Mapping[str, Any]) -> str:
    """Sort vnp_* params alphabetically and URL-encode values using quote_plus (VNPAY spec)."""
    filtered = [
        (k, str(v))
        for k, v in sorted(params.items())
        if k.startswith("vnp_")
        and k not in ("vnp_SecureHash", "vnp_SecureHashType")
        and v is not None
        and str(v) != ""
    ]
    return "&".join(f"{k}={urllib.parse.quote_plus(v)}" for k, v in filtered)


def create_hmac_sha512(hash_secret: str, data: str) -> str:
    """Compute lowercase hexadecimal HMAC-SHA512 checksum."""
    return hmac.new(
        hash_secret.encode("utf-8"),
        data.encode("utf-8"),
        hashlib.sha512,
    ).hexdigest()


def build_payment_url(
    txn_ref: str,
    amount_vnd: int,
    order_info: str,
    ip_addr: str = "127.0.0.1",
    return_url: Optional[str] = None,
    locale: str = "vn",
    bank_code: Optional[str] = None,
    expire_minutes: int = 15,
) -> Dict[str, Any]:
    """
    Build a signed VNPAY Sandbox v2.1.0 payment URL.

    Rule reminders:
    - `vnp_Amount` is `amount_vnd * 100`.
    - `vnp_CreateDate` and `vnp_ExpireDate` use GMT+7 in `yyyyMMddHHmmss` format.
    - `vnp_OrderInfo` is ASCII without diacritics or special symbols.
    """
    cfg = get_vnpay_config()
    now_vn = datetime.now(VN_TZ)
    create_date = now_vn.strftime("%Y%m%d%H%M%S")
    expire_date = (now_vn + timedelta(minutes=expire_minutes)).strftime("%Y%m%d%H%M%S")

    clean_info = sanitize_order_info(order_info)

    params: Dict[str, Any] = {
        "vnp_Version": "2.1.0",
        "vnp_Command": "pay",
        "vnp_TmnCode": cfg["tmn_code"],
        "vnp_Amount": int(amount_vnd) * 100,
        "vnp_CurrCode": "VND",
        "vnp_TxnRef": txn_ref,
        "vnp_OrderInfo": clean_info,
        "vnp_OrderType": "other",
        "vnp_Locale": locale if locale in ("vn", "en") else "vn",
        "vnp_ReturnUrl": return_url or cfg["return_url"],
        "vnp_IpAddr": ip_addr or "127.0.0.1",
        "vnp_CreateDate": create_date,
        "vnp_ExpireDate": expire_date,
    }
    if bank_code:
        params["vnp_BankCode"] = bank_code

    query_string = _build_sorted_query_string(params)
    secure_hash = create_hmac_sha512(cfg["hash_secret"], query_string)
    payment_url = f"{cfg['vnp_url']}?{query_string}&vnp_SecureHash={secure_hash}"

    return {
        "payment_url": payment_url,
        "txn_ref": txn_ref,
        "amount_vnd": int(amount_vnd),
        "vnp_amount": int(amount_vnd) * 100,
        "create_date": create_date,
        "expire_date": expire_date,
        "order_info": clean_info,
        "secure_hash": secure_hash,
        "params": params,
    }


def verify_vnpay_signature(
    params: Mapping[str, Any],
    hash_secret: Optional[str] = None,
) -> bool:
    """
    Verify incoming VNPAY Return URL or IPN query parameters using HMAC-SHA512.
    Removes `vnp_SecureHash` and `vnp_SecureHashType` before recomputing checksum.
    """
    received_hash = str(params.get("vnp_SecureHash", "") or "").strip()
    if not received_hash:
        return False

    secret = hash_secret or get_vnpay_config()["hash_secret"]
    query_string = _build_sorted_query_string(params)
    expected_hash = create_hmac_sha512(secret, query_string)
    return hmac.compare_digest(expected_hash.lower(), received_hash.lower())


def describe_response_code(code: str) -> str:
    """Return human-readable explanation for a VNPAY vnp_ResponseCode."""
    return VNP_RESPONSE_MESSAGES.get(str(code), f"Unknown response code ({code})")


def query_vnpay_transaction(
    txn_ref: str,
    transaction_date: str,
    order_info: str = "Query transaction status",
    ip_addr: str = "127.0.0.1",
) -> Dict[str, Any]:
    """
    Reconcile a transaction directly with VNPAY QueryDR API (POST JSON).
    Signature is built by joining fields with '|'.
    """
    cfg = get_vnpay_config()
    request_id = uuid.uuid4().hex[:16]
    version = "2.1.0"
    command = "querydr"
    tmn_code = cfg["tmn_code"]
    create_date = datetime.now(VN_TZ).strftime("%Y%m%d%H%M%S")
    clean_info = sanitize_order_info(order_info)

    raw_data = "|".join(
        [
            request_id,
            version,
            command,
            tmn_code,
            txn_ref,
            transaction_date,
            create_date,
            ip_addr,
            clean_info,
        ]
    )
    secure_hash = create_hmac_sha512(cfg["hash_secret"], raw_data)

    payload = {
        "vnp_RequestId": request_id,
        "vnp_Version": version,
        "vnp_Command": command,
        "vnp_TmnCode": tmn_code,
        "vnp_TxnRef": txn_ref,
        "vnp_OrderInfo": clean_info,
        "vnp_TransactionDate": transaction_date,
        "vnp_CreateDate": create_date,
        "vnp_IpAddr": ip_addr,
        "vnp_SecureHash": secure_hash,
    }
    resp = requests.post(cfg["api_url"], json=payload, timeout=15)
    resp.raise_for_status()
    return resp.json()
