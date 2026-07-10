"""Bearer-token authentication."""

from __future__ import annotations

import hmac
import os

from fastapi import Header, HTTPException, status


def require_api_key(authorization: str | None = Header(default=None)) -> None:
    server_key = os.getenv("TGA_API_KEY")
    if not server_key:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server configuration error: TGA_API_KEY is not set.",
        )
    if authorization is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing Authorization header.")
    scheme, separator, token = authorization.partition(" ")
    if not separator or scheme.lower() != "bearer" or not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Use Authorization: Bearer <TGA_API_KEY>.")
    if not hmac.compare_digest(token, server_key):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid bearer token.")
