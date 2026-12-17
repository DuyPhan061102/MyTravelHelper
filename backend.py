"""
FastAPI Payment Backend for MyTravelHelper (VNPAY Sandbox + Firebase).

Responsibilities:
1. Authenticate protected endpoints via Firebase ID Token (`Authorization: Bearer <token>`).
2. Create `pending` orders in Cloud Firestore and generate HMAC-SHA512 signed VNPAY URLs
   (keeping `vnp_HashSecret` strictly on the backend).
3. Receive server-to-server VNPAY IPN callbacks (`GET /vnpay_ipn`), verify checksum,
   order existence, amount, and idempotency status, update Firestore, and return exact
   VNPAY `RspCode` JSON (`97`, `01`, `04`, `02`, `00`).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from firebase_service import (
    create_order_record,
    get_order_record,
    list_orders_for_user,
    update_order_from_ipn,
    verify_firebase_id_token,
)
from vnpay_service import (
    TRAVEL_PACKAGES,
    build_payment_url,
    describe_response_code,
    generate_txn_ref,
    query_vnpay_transaction,
    verify_vnpay_signature,
)

load_dotenv()

app = FastAPI(
    title="MyTravelHelper Payment Backend",
    description="FastAPI backend for Firebase Authentication, Cloud Firestore orders, and VNPAY Sandbox IPN.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request Schemas & Auth Dependency
# ---------------------------------------------------------------------------

class CreateOrderRequest(BaseModel):
    package_id: Optional[str] = Field(default=None, description="Optional preset package ID")
    package_name: str = Field(..., min_length=2, max_length=150)
    amount_vnd: int = Field(..., ge=10000, le=500000000, description="Amount in VND (min 10,000 VND)")
    locale: str = Field(default="vn", pattern="^(vn|en)$")
    return_url: Optional[str] = Field(default=None, description="Optional Return URL override")


def require_authenticated_user(authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    """FastAPI dependency: verify Firebase ID Token in `Authorization: Bearer <token>`."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Authorization Bearer token.")

    id_token = authorization.split(" ", 1)[1].strip()
    if not id_token:
        raise HTTPException(status_code=401, detail="Empty Firebase ID token.")

    try:
        return verify_firebase_id_token(id_token)
    except Exception as exc:
        raise HTTPException(status_code=401, detail=f"Invalid or expired Firebase ID token: {exc}")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "ok", "service": "MyTravelHelper Payment Backend"}


@app.get("/api/packages")
def get_travel_packages():
    """Return available MyTravelHelper travel packages."""
    return {"packages": list(TRAVEL_PACKAGES.values())}


@app.post("/api/orders")
def create_order_and_payment_url(
    payload: CreateOrderRequest,
    request: Request,
    user: Dict[str, Any] = Depends(require_authenticated_user),
):
    """
    Create a pending order in Firestore for the authenticated user and return a
    signed VNPAY Sandbox payment URL.
    """
    txn_ref = generate_txn_ref("MTH")
    client_ip = request.client.host if request.client else "127.0.0.1"
    raw_info = f"Thanh toan {payload.package_name} ma don {txn_ref}"

    vnp_data = build_payment_url(
        txn_ref=txn_ref,
        amount_vnd=payload.amount_vnd,
        order_info=raw_info,
        ip_addr=client_ip,
        return_url=payload.return_url,
        locale=payload.locale,
    )

    order_doc = create_order_record(
        txn_ref=txn_ref,
        user_uid=user["uid"],
        user_email=user["email"],
        package_name=payload.package_name,
        amount_vnd=payload.amount_vnd,
        order_info=vnp_data["order_info"],
        vnp_create_date=vnp_data["create_date"],
    )

    return {
        "order": order_doc,
        "payment_url": vnp_data["payment_url"],
    }


@app.get("/api/orders")
def get_my_orders(user: Dict[str, Any] = Depends(require_authenticated_user)):
    """List orders belonging to the signed-in user from Cloud Firestore."""
    orders = list_orders_for_user(user["uid"])
    return {"orders": orders}


@app.get("/api/orders/{txn_ref}")
def get_order_detail(
    txn_ref: str,
    user: Dict[str, Any] = Depends(require_authenticated_user),
):
    """Fetch a specific order owned by the signed-in user."""
    order = get_order_record(txn_ref)
    if not order:
        raise HTTPException(status_code=404, detail="Order not found.")
    if order.get("user_uid") != user["uid"]:
        raise HTTPException(status_code=403, detail="Not authorized to view this order.")
    return {"order": order}


@app.post("/api/orders/{txn_ref}/reconcile")
def reconcile_order_via_querydr(
    txn_ref: str,
    request: Request,
    user: Dict[str, Any] = Depends(require_authenticated_user),
):
    """
    Optional extended feature: Reconcile a pending order using VNPAY QueryDR API
    (useful if IPN could not reach localhost).
    """
    order = get_order_record(txn_ref)
    if not order:
        raise HTTPException(status_code=404, detail="Order not found.")
    if order.get("user_uid") != user["uid"]:
        raise HTTPException(status_code=403, detail="Not authorized to reconcile this order.")

    client_ip = request.client.host if request.client else "127.0.0.1"
    qdr = query_vnpay_transaction(
        txn_ref=txn_ref,
        transaction_date=order["vnp_create_date"],
        order_info=f"QueryDR {txn_ref}",
        ip_addr=client_ip,
    )

    if order.get("status") == "pending" and qdr.get("vnp_ResponseCode") == "00":
        tx_status = str(qdr.get("vnp_TransactionStatus", ""))
        if tx_status == "00":
            update_order_from_ipn(
                txn_ref=txn_ref,
                new_status="paid",
                vnp_response_code="00",
                vnp_transaction_status="00",
                vnp_transaction_no=qdr.get("vnp_TransactionNo"),
                vnp_bank_code=qdr.get("vnp_BankCode"),
                vnp_pay_date=qdr.get("vnp_PayDate"),
            )
        elif tx_status and tx_status != "01":
            update_order_from_ipn(
                txn_ref=txn_ref,
                new_status="failed",
                vnp_response_code=str(qdr.get("vnp_ResponseCode", "")),
                vnp_transaction_status=tx_status,
                vnp_transaction_no=qdr.get("vnp_TransactionNo"),
                vnp_bank_code=qdr.get("vnp_BankCode"),
                vnp_pay_date=qdr.get("vnp_PayDate"),
            )

    updated_order = get_order_record(txn_ref)
    return {"querydr": qdr, "order": updated_order}


@app.get("/vnpay_ipn")
def vnpay_ipn_callback(request: Request):
    """
    VNPAY Server-to-Server IPN Endpoint.

    Verification order (strictly per VNPAY spec):
    1. Verify HMAC-SHA512 signature -> RspCode "97" if invalid
    2. Check order exists in Firestore -> RspCode "01" if not found
    3. Check vnp_Amount matches order amount * 100 -> RspCode "04" if mismatch
    4. Check order status is still pending (idempotency) -> RspCode "02" if already confirmed
    5. Update status to 'paid' (if vnp_ResponseCode == '00' and vnp_TransactionStatus == '00')
       else 'failed', and return RspCode "00" ("Confirm Success").
    """
    params = dict(request.query_params)

    # 1. Verify HMAC-SHA512 checksum BEFORE any database or business logic
    if not verify_vnpay_signature(params):
        return {"RspCode": "97", "Message": "Invalid signature"}

    txn_ref = params.get("vnp_TxnRef", "")
    vnp_amount_raw = params.get("vnp_Amount", "0")
    response_code = str(params.get("vnp_ResponseCode", ""))
    transaction_status = str(params.get("vnp_TransactionStatus", ""))

    # 2. Check order existence in Firestore
    order = get_order_record(txn_ref)
    if not order:
        return {"RspCode": "01", "Message": "Order not found"}

    # 3. Validate payment amount (VNPAY sends amount * 100)
    try:
        vnp_amount = int(vnp_amount_raw)
    except ValueError:
        return {"RspCode": "04", "Message": "Invalid amount"}

    if vnp_amount != int(order["amount_vnd"]) * 100:
        return {"RspCode": "04", "Message": "Invalid amount"}

    # 4. Idempotency check: prevent duplicate confirmation on VNPAY retries
    if order.get("status") != "pending":
        return {"RspCode": "02", "Message": "Order already confirmed"}

    # 5. Confirm payment outcome & update Firestore
    if response_code == "00" and transaction_status == "00":
        new_status = "paid"
    else:
        new_status = "failed"

    update_order_from_ipn(
        txn_ref=txn_ref,
        new_status=new_status,
        vnp_response_code=response_code,
        vnp_transaction_status=transaction_status,
        vnp_transaction_no=params.get("vnp_TransactionNo"),
        vnp_bank_code=params.get("vnp_BankCode"),
        vnp_pay_date=params.get("vnp_PayDate"),
    )

    return {"RspCode": "00", "Message": "Confirm Success"}


@app.get("/api/vnpay/verify-return")
def verify_return_params(request: Request):
    """
    Helper endpoint so Streamlit can ask the backend to verify Return URL checksum
    without ever exposing `vnp_HashSecret` to the frontend!
    """
    params = dict(request.query_params)
    valid = verify_vnpay_signature(params)
    code = str(params.get("vnp_ResponseCode", ""))
    tx_status = str(params.get("vnp_TransactionStatus", ""))
    return {
        "valid_signature": valid,
        "txn_ref": params.get("vnp_TxnRef", ""),
        "amount_vnd": int(params.get("vnp_Amount", 0)) // 100 if str(params.get("vnp_Amount", "")).isdigit() else 0,
        "response_code": code,
        "transaction_status": tx_status,
        "message": describe_response_code(code),
        "is_success": valid and code == "00" and (tx_status in ("", "00")),
    }
