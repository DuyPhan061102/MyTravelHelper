"""
Firebase Service Module for MyTravelHelper.

Splits Firebase responsibilities cleanly per official best practices:
1. Frontend Authentication (Sign-Up / Sign-In): Uses Firebase Auth REST API with
   `FIREBASE_WEB_API_KEY` (does NOT use deprecated `pyrebase`).
2. Backend Verification & Storage: Uses `firebase-admin` SDK initialized with a
   Service Account Key JSON (`FIREBASE_SERVICE_ACCOUNT_PATH`) to verify ID tokens
   and read/write order records in Cloud Firestore.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import firebase_admin
import requests
from dotenv import load_dotenv
from firebase_admin import auth as fb_auth
from firebase_admin import credentials, firestore
from google.cloud.firestore_v1.base_query import FieldFilter

load_dotenv()

FIREBASE_AUTH_BASE = "https://identitytoolkit.googleapis.com/v1/accounts"
ORDERS_COLLECTION = "orders"


# ---------------------------------------------------------------------------
# 1. Frontend Auth REST API (Sign-Up & Sign-In via Email/Password)
# ---------------------------------------------------------------------------

def _get_web_api_key() -> str:
    key = os.getenv("FIREBASE_WEB_API_KEY", "").strip()
    if not key:
        raise ValueError("Missing FIREBASE_WEB_API_KEY in environment variables (.env).")
    return key


def firebase_sign_up(email: str, password: str) -> Dict[str, Any]:
    """Register a new user with Email/Password via Firebase Auth REST API."""
    api_key = _get_web_api_key()
    url = f"{FIREBASE_AUTH_BASE}:signUp?key={api_key}"
    resp = requests.post(
        url,
        json={"email": email.strip(), "password": password, "returnSecureToken": True},
        timeout=15,
    )
    data = resp.json()
    if resp.status_code != 200:
        err_msg = data.get("error", {}).get("message", "Sign-up failed")
        raise RuntimeError(f"Firebase Sign-Up Error: {err_msg}")
    return {
        "uid": data["localId"],
        "email": data["email"],
        "id_token": data["idToken"],
        "refresh_token": data.get("refreshToken", ""),
        "expires_in": int(data.get("expiresIn", 3600)),
    }


def firebase_sign_in(email: str, password: str) -> Dict[str, Any]:
    """Sign in an existing user with Email/Password via Firebase Auth REST API."""
    api_key = _get_web_api_key()
    url = f"{FIREBASE_AUTH_BASE}:signInWithPassword?key={api_key}"
    resp = requests.post(
        url,
        json={"email": email.strip(), "password": password, "returnSecureToken": True},
        timeout=15,
    )
    data = resp.json()
    if resp.status_code != 200:
        err_msg = data.get("error", {}).get("message", "Sign-in failed")
        raise RuntimeError(f"Firebase Sign-In Error: {err_msg}")
    return {
        "uid": data["localId"],
        "email": data["email"],
        "id_token": data["idToken"],
        "refresh_token": data.get("refreshToken", ""),
        "expires_in": int(data.get("expiresIn", 3600)),
    }


# ---------------------------------------------------------------------------
# 2. Backend Firebase Admin SDK (ID Token Verification & Cloud Firestore)
# ---------------------------------------------------------------------------

def init_firebase_admin():
    """Initialize Firebase Admin SDK singleton from FIREBASE_SERVICE_ACCOUNT_PATH."""
    if firebase_admin._apps:
        return firebase_admin.get_app()

    sa_path_str = os.getenv("FIREBASE_SERVICE_ACCOUNT_PATH", "firebase_service_account.json").strip()
    sa_path = Path(sa_path_str)
    if not sa_path.is_absolute():
        sa_path = Path(__file__).resolve().parent / sa_path

    if not sa_path.is_file():
        raise FileNotFoundError(
            f"Firebase service account key file not found at '{sa_path}'. "
            "Set FIREBASE_SERVICE_ACCOUNT_PATH in .env."
        )

    cred = credentials.Certificate(str(sa_path))
    return firebase_admin.initialize_app(cred)


def get_firestore_client():
    """Return an authenticated Cloud Firestore client."""
    init_firebase_admin()
    return firestore.client()


def verify_firebase_id_token(id_token: str) -> Dict[str, Any]:
    """Verify a Firebase ID Token sent by the frontend and return decoded user claims."""
    init_firebase_admin()
    decoded = fb_auth.verify_id_token(id_token)
    return {
        "uid": decoded["uid"],
        "email": decoded.get("email", ""),
    }


def create_order_record(
    txn_ref: str,
    user_uid: str,
    user_email: str,
    package_name: str,
    amount_vnd: int,
    order_info: str,
    vnp_create_date: str,
) -> Dict[str, Any]:
    """Persist a new order document in Cloud Firestore with initial status='pending'."""
    db = get_firestore_client()
    now_iso = datetime.now(timezone.utc).isoformat()
    order_doc: Dict[str, Any] = {
        "txn_ref": txn_ref,
        "user_uid": user_uid,
        "user_email": user_email,
        "package_name": package_name,
        "amount_vnd": int(amount_vnd),
        "vnp_amount": int(amount_vnd) * 100,
        "order_info": order_info,
        "status": "pending",
        "vnp_create_date": vnp_create_date,
        "vnp_response_code": None,
        "vnp_transaction_status": None,
        "vnp_transaction_no": None,
        "vnp_bank_code": None,
        "vnp_pay_date": None,
        "created_at": now_iso,
        "updated_at": now_iso,
    }
    db.collection(ORDERS_COLLECTION).document(txn_ref).set(order_doc)
    return order_doc


def get_order_record(txn_ref: str) -> Optional[Dict[str, Any]]:
    """Fetch a single order document by its `txn_ref`."""
    db = get_firestore_client()
    snap = db.collection(ORDERS_COLLECTION).document(txn_ref).get()
    if not snap.exists:
        return None
    return snap.to_dict()


def update_order_from_ipn(
    txn_ref: str,
    new_status: str,
    vnp_response_code: str,
    vnp_transaction_status: str,
    vnp_transaction_no: Optional[str] = None,
    vnp_bank_code: Optional[str] = None,
    vnp_pay_date: Optional[str] = None,
) -> None:
    """Update order payment status in Cloud Firestore upon verified VNPAY IPN."""
    db = get_firestore_client()
    db.collection(ORDERS_COLLECTION).document(txn_ref).update(
        {
            "status": new_status,
            "vnp_response_code": vnp_response_code,
            "vnp_transaction_status": vnp_transaction_status,
            "vnp_transaction_no": vnp_transaction_no,
            "vnp_bank_code": vnp_bank_code,
            "vnp_pay_date": vnp_pay_date,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
    )


def list_orders_for_user(user_uid: str, limit: int = 25) -> List[Dict[str, Any]]:
    """Return all orders belonging to `user_uid`, sorted newest first."""
    db = get_firestore_client()
    docs = (
        db.collection(ORDERS_COLLECTION)
        .where(filter=FieldFilter("user_uid", "==", user_uid))
        .stream()
    )
    orders = [d.to_dict() for d in docs]
    orders.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    return orders[:limit]
