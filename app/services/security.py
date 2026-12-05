import hmac
import ipaddress
import re
import uuid
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse
from fastapi import Header, HTTPException, Request
from app.config import settings


def verify_admin_access(
    request: Request,
    x_admin_key: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
) -> bool:
    """
    Enforces administrative authentication when ADMIN_API_KEY is configured,
    REQUIRE_AUTH is enabled, or ENVIRONMENT != 'development'.
    Preserves seamless local access only in explicit unconfigured development mode.
    """
    configured_key = (getattr(settings, "ADMIN_API_KEY", "") or "").strip()
    require_auth = bool(getattr(settings, "REQUIRE_AUTH", False))
    is_dev = (getattr(settings, "ENVIRONMENT", "development") or "development").strip().lower() == "development"

    token = (x_admin_key or "").strip()
    if not token and authorization:
        parts = authorization.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            token = parts[1].strip()

    if configured_key:
        if not token or not hmac.compare_digest(token, configured_key):
            raise HTTPException(status_code=401, detail="Unauthorized: Invalid or missing Admin API key")
        return True

    if require_auth or not is_dev:
        raise HTTPException(status_code=503, detail="Admin authentication required but ADMIN_API_KEY is not configured")

    if token:
        # Reject arbitrary credentials when no admin key is configured
        raise HTTPException(status_code=401, detail="Unauthorized: Invalid Admin API key")

    return True


def sanitize_upload_filename(filename: Optional[str], fallback: str = "upload.bin") -> str:
    """
    Validates uploaded filenames against path traversal and illegal characters.
    Returns a safe normalized filename or raises HTTP 400.
    """
    raw = (filename or fallback).strip()
    if not raw or "\x00" in raw:
        raise HTTPException(status_code=400, detail="Invalid filename")
    if ".." in raw or "/" in raw or "\\" in raw:
        raise HTTPException(status_code=400, detail="Invalid filename: path traversal is not allowed")

    safe_base = Path(raw).name
    if not safe_base or safe_base in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid filename")

    # Replace unusual control/filesystem characters while preserving extensions
    cleaned = re.sub(r"[^A-Za-z0-9._\-\s]", "_", safe_base).strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Invalid filename")
    return cleaned


def safe_upload_path(upload_dir: Path, filename: Optional[str], fallback: str = "upload.bin") -> Path:
    """Constructs a unique upload path strictly contained inside upload_dir."""
    clean_name = sanitize_upload_filename(filename, fallback=fallback)
    base_resolved = upload_dir.resolve()
    target = (upload_dir / f"{uuid.uuid4().hex[:6]}_{clean_name}").resolve()
    if not target.is_relative_to(base_resolved):
        raise HTTPException(status_code=400, detail="Invalid upload destination path")
    return target


def validate_external_provider_url(url: str) -> str:
    """
    Validates external provider URLs (e.g. ollama_base_url) against SSRF risks.
    Permits http/https to localhost/LAN/public hosts while blocking metadata & link-local IPs.
    """
    clean = (url or "").strip().rstrip("/")
    if not clean:
        raise ValueError("Provider URL cannot be empty")
    parsed = urlparse(clean)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Provider URL must use http or https")
    if not parsed.hostname:
        raise ValueError("Provider URL must include a valid hostname")
    if parsed.username or parsed.password:
        raise ValueError("Provider URL must not contain embedded credentials")

    host_lower = parsed.hostname.lower()
    blocked_hosts = {"169.254.169.254", "metadata.google.internal", "metadata.azure.internal", "100.100.100.200", "0.0.0.0"}
    if host_lower in blocked_hosts:
        raise ValueError(f"Blocked provider URL host: {host_lower}")

    try:
        ip_obj = ipaddress.ip_address(host_lower)
        if ip_obj.is_link_local or ip_obj.is_unspecified or ip_obj.is_multicast:
            raise ValueError(f"Blocked link-local or unspecified IP address: {host_lower}")
    except ValueError as e:
        # ip_address raises ValueError for domain names — only re-raise our own block message
        if "Blocked" in str(e):
            raise

    return clean
