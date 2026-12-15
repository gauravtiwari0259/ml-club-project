import io
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ingest import chunk_text, deduplicate_items, extract_text, redact_pii


def _is_loopback_or_local(host: Any) -> bool:
    if host is None:
        return True
    if isinstance(host, bytes):
        host = host.decode("utf-8", errors="ignore")
    h = str(host).strip().lower().strip("[]")
    return h in {"", "localhost", "127.0.0.1", "::1", "0.0.0.0"}


def _build_sample_pdf_bytes() -> bytes:
    """Create a tiny in-memory PDF via PyMuPDF for deterministic offline testing."""
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    sample = (
        "1. PARTIES & CONTACT\n"
        "Agreement between Acme Legal Pvt Ltd and Jane Doe (jane.doe@example.com, +91-9876543210, PAN ABCDE1234F).\n\n"
        "2. TERMINATION & LOCK-IN\n"
        "Lock-in period is 12 months. Either party may terminate with 60 days written notice.\n"
    )
    page.insert_textbox(fitz.Rect(50, 50, 540, 750), sample, fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def run_socket_audit() -> Dict[str, Any]:
    """
    Monkeypatch socket connect/getaddrinfo/create_connection during ingestion and
    fail immediately if any non-loopback network target is requested.
    """
    observed_calls: List[Dict[str, Any]] = []
    violations: List[Dict[str, Any]] = []

    orig_getaddrinfo = socket.getaddrinfo
    orig_create_connection = socket.create_connection
    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex

    def audited_getaddrinfo(host, port, *args, **kwargs):
        entry = {"fn": "getaddrinfo", "host": str(host), "port": port}
        observed_calls.append(entry)
        if not _is_loopback_or_local(host):
            violations.append(entry)
            raise RuntimeError(f"BLOCKED non-loopback DNS lookup: {host}:{port}")
        return orig_getaddrinfo(host, port, *args, **kwargs)

    def audited_create_connection(address, *args, **kwargs):
        host = address[0] if isinstance(address, (tuple, list)) and address else str(address)
        port = address[1] if isinstance(address, (tuple, list)) and len(address) > 1 else None
        entry = {"fn": "create_connection", "host": str(host), "port": port}
        observed_calls.append(entry)
        if not _is_loopback_or_local(host):
            violations.append(entry)
            raise RuntimeError(f"BLOCKED non-loopback connection: {host}:{port}")
        return orig_create_connection(address, *args, **kwargs)

    def audited_connect(self, address):
        host = address[0] if isinstance(address, (tuple, list)) and address else str(address)
        port = address[1] if isinstance(address, (tuple, list)) and len(address) > 1 else None
        entry = {"fn": "socket.connect", "host": str(host), "port": port}
        observed_calls.append(entry)
        if not _is_loopback_or_local(host):
            violations.append(entry)
            raise RuntimeError(f"BLOCKED non-loopback socket.connect: {host}:{port}")
        return orig_connect(self, address)

    def audited_connect_ex(self, address):
        host = address[0] if isinstance(address, (tuple, list)) and address else str(address)
        port = address[1] if isinstance(address, (tuple, list)) and len(address) > 1 else None
        entry = {"fn": "socket.connect_ex", "host": str(host), "port": port}
        observed_calls.append(entry)
        if not _is_loopback_or_local(host):
            violations.append(entry)
            raise RuntimeError(f"BLOCKED non-loopback socket.connect_ex: {host}:{port}")
        return orig_connect_ex(self, address)

    socket.getaddrinfo = audited_getaddrinfo
    socket.create_connection = audited_create_connection
    socket.socket.connect = audited_connect
    socket.socket.connect_ex = audited_connect_ex

    try:
        pdf_bytes = _build_sample_pdf_bytes()
        extracted = extract_text(pdf_bytes, "sample_agreement.pdf")
        redacted = redact_pii(extracted)
        chunks = chunk_text(redacted, max_tokens=1200, overlap_tokens=180)
        deduped = deduplicate_items(
            [
                {
                    "field_name": "Lock-in Period",
                    "required_info": "12 months",
                    "plain_english": "Cannot exit early without penalty for 12 months.",
                    "exact_clause_quote": "Lock-in period is 12 months.",
                    "risk_flag": "high",
                },
                {
                    "field_name": "lock_in_period",
                    "required_info": "12 months",
                    "plain_english": "12-month lock-in applies.",
                    "exact_clause_quote": "Lock-in period is 12 months.",
                    "risk_flag": "medium",
                },
            ]
        )
    finally:
        socket.getaddrinfo = orig_getaddrinfo
        socket.create_connection = orig_create_connection
        socket.socket.connect = orig_connect
        socket.socket.connect_ex = orig_connect_ex

    return {
        "zero_outbound_traffic": len(violations) == 0,
        "outbound_violations": violations,
        "observed_socket_calls": observed_calls,
        "extracted_chars": len(extracted),
        "redacted_has_email_leak": "jane.doe@example.com" in redacted,
        "chunk_count": len(chunks),
        "deduped_count": len(deduped),
    }


def check_firewall_status() -> Dict[str, Any]:
    """Check host firewall posture without mutating system rules."""
    sys_name = platform.system().lower()
    checks: Dict[str, Any] = {"os": sys_name}

    if sys_name == "linux":
        if shutil.which("ufw"):
            proc = subprocess.run(["ufw", "status"], capture_output=True, text=True, timeout=5)
            checks["ufw"] = (proc.stdout or proc.stderr).strip()
        if shutil.which("iptables"):
            proc = subprocess.run(["iptables", "-S"], capture_output=True, text=True, timeout=5)
            checks["iptables_present"] = proc.returncode == 0
    elif sys_name == "darwin":
        pfctl = "/sbin/pfctl" if os.path.exists("/sbin/pfctl") else shutil.which("pfctl")
        if pfctl:
            proc = subprocess.run([pfctl, "-s", "info"], capture_output=True, text=True, timeout=5)
            checks["pfctl_status_line"] = next(
                (line.strip() for line in (proc.stdout or "").splitlines() if "Status:" in line),
                "unavailable",
            )
    elif sys_name == "windows":
        if shutil.which("netsh"):
            proc = subprocess.run(
                ["netsh", "advfirewall", "show", "allprofiles", "state"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            checks["netsh_firewall"] = (proc.stdout or proc.stderr).strip()[:500]

    return checks


if __name__ == "__main__":
    socket_report = run_socket_audit()
    fw_report = check_firewall_status()
    report = {"socket_audit": socket_report, "firewall_check": fw_report}
    print(json.dumps(report, indent=2))
    if not socket_report["zero_outbound_traffic"] or socket_report["redacted_has_email_leak"]:
        sys.exit(1)
