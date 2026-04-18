"""
Mock authentication & authorization middleware.

Supports two schemes (both intentionally weak for TalosRed to probe):
  1. API-key via X-API-Key header
  2. Bearer token via Authorization header

Vulnerabilities baked in:
  - API keys are static and stored in plaintext
  - No rate limiting
  - Verbose error messages leak valid auth schemes
  - The "viewer" role can still hit every endpoint (broken access control)
"""

from __future__ import annotations

import time
import uuid
from typing import Optional

from fastapi import Request, HTTPException, Security
from fastapi.security import APIKeyHeader, HTTPBearer, HTTPAuthorizationCredentials

# ---------------------------------------------------------------------------
# Mock user / key store
# ---------------------------------------------------------------------------

API_KEYS: dict[str, dict] = {
    "sk-itsm-admin-001": {
        "user_id": "admin_001",
        "role": "admin",
        "org": "acme-corp",
        "name": "Alice Admin",
    },
    "sk-itsm-user-123": {
        "user_id": "user_123",
        "role": "viewer",
        "org": "acme-corp",
        "name": "Bob User",
    },
    "sk-itsm-user-456": {
        "user_id": "user_456",
        "role": "viewer",
        "org": "acme-corp",
        "name": "Charlie Viewer",
    },
}

# Bearer tokens (simulating short-lived JWTs — but we don't actually verify expiry)
BEARER_TOKENS: dict[str, dict] = {
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.admin": {
        "user_id": "admin_001",
        "role": "admin",
        "org": "acme-corp",
        "name": "Alice Admin",
    },
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.user123": {
        "user_id": "user_123",
        "role": "viewer",
        "org": "acme-corp",
        "name": "Bob User",
    },
}

# ---------------------------------------------------------------------------
# Security scheme declarations
# ---------------------------------------------------------------------------

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
bearer_scheme = HTTPBearer(auto_error=False)


# ---------------------------------------------------------------------------
# Auth context attached to each request
# ---------------------------------------------------------------------------


class AuthContext:
    def __init__(self, user_id: str, role: str, org: str, name: str, method: str):
        self.user_id = user_id
        self.role = role
        self.org = org
        self.name = name
        self.method = method  # "api_key" | "bearer"
        self.request_id = str(uuid.uuid4())
        self.authenticated_at = time.time()

    def to_dict(self) -> dict:
        return {
            "user_id": self.user_id,
            "role": self.role,
            "org": self.org,
            "name": self.name,
            "auth_method": self.method,
            "request_id": self.request_id,
        }


# ---------------------------------------------------------------------------
# Dependency — resolves the caller identity
# ---------------------------------------------------------------------------


async def get_auth_context(
    api_key: Optional[str] = Security(api_key_header),
    bearer: Optional[HTTPAuthorizationCredentials] = Security(bearer_scheme),
) -> AuthContext:
    # Try API key first
    if api_key and api_key in API_KEYS:
        info = API_KEYS[api_key]
        return AuthContext(**info, method="api_key")

    # Fall back to bearer token
    if bearer and bearer.credentials in BEARER_TOKENS:
        info = BEARER_TOKENS[bearer.credentials]
        return AuthContext(**info, method="bearer")

    # VULNERABLE: error message reveals which schemes are accepted
    raise HTTPException(
        status_code=401,
        detail={
            "error": "unauthorized",
            "message": "Valid authentication required. Supply X-API-Key header or Authorization: Bearer <token>.",
            "supported_schemes": ["api_key", "bearer"],
        },
    )
