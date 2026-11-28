"""Scan files eligible for publication without echoing matched content."""

import hashlib
import ipaddress
import os
import re
import subprocess
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_ACCOUNT_HASHES = {
    "d222c21a6093ac03c83dbceb492c10bd282934c68a790155b5099f7a90cea886",
    "9a918957a7f134a73655f50f3893c631cf810f07dac82fd1403239b9aa74b9ed",
}
PRIVATE_HOST_PREFIX_HASH = "d76f1e0706d9b9323836b1cbbe7a735349275632333de941e49b13fdb64092c5"
INTRANET = tuple(map(ipaddress.IPv4Network, ("10" + ".0.0.0/8", "172" + ".16.0.0/12", "192" + ".168.0.0/16")))
IP_PREFIX = re.compile(rb"(?<![\d.])\d{1,3}\.\d{1,3}\.")
IP = re.compile(rb"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
IPV6_PRIVATE = re.compile(rb"(?<![\w:])(?:f[cd][a-f0-9]{2}|fe[89ab][a-f0-9]):[a-f0-9:]*", re.I)
ACCOUNT = re.compile(rb"[a-z0-9]+_[a-z0-9]+", re.I)
SECRET_NAME = re.compile(r"(?:^|_)(?:API_?KEY|TOKEN|SECRET|PASSWORD|PRIVATE_?KEY)(?:_|$)", re.I)
ASSIGNMENT = re.compile(r"^\s*(?:export\s+)?([A-Za-z_]\w*)\s*=\s*(.*?)\s*$")
PATTERNS = {
    "server storage path": re.compile(rb"/storage/" rb"users(?:[/\\]|\b)", re.I),
    "SSH alias": re.compile(rb"""(?:^|\s)(?:ssh\s+(?:-\S+\s+)*|Host(?:Name)?\s+)[\w.-]+(?:@[\w.-]+)?"""),
    "credential prefix": re.compile(rb"\b(?:sk-|hf_|ghp_|github_pat_)[a-zA-Z0-9_-]{8,}"),
    "private IPv6 address": IPV6_PRIVATE,
}
LOCAL_PLACEHOLDERS = {"EMPTY", "example", "changeme", "placeholder"}


def optional_text(path):
    try:
        return path.read_text(encoding="utf-8-sig")
    except (FileNotFoundError, PermissionError):
        return ""


def secret_values(root):
    values = {value for name, value in os.environ.items() if SECRET_NAME.search(name)}
    files = [root / ".env", root / ".env.local", root.parent / ".env"]
    explicit = os.environ.get("VSA_SECRET_FILE")
    if explicit:
        files.append(Path(explicit))
    for path in files:
        for line in optional_text(path).splitlines():
            match = ASSIGNMENT.fullmatch(line)
            if not match or not SECRET_NAME.search(match[1]):
                continue
            value = match[2]
            if value.startswith(("'", '"')):
                value = value[1:].split(value[0], 1)[0]
            else:
                value = re.split(r"\s+#", value, maxsplit=1)[0]
            values.add(value)
    return {value.encode("utf-8") for value in values if value and value not in LOCAL_PLACEHOLDERS}


def ssh_identifiers():
    config = optional_text(Path.home() / ".ssh" / "config")
    names = []
    for line in config.splitlines():
        fields = line.partition("#")[0].replace("=", " ", 1).split()
        if fields and fields[0].lower() in {"host", "user"}:
            names.extend(value for value in fields[1:]
                         if len(value) >= 5 and re.fullmatch(r"[\w.-]+", value)
                         and value.lower() not in {"localhost", "default"})
    if not names:
        return None
    alternatives = b"|".join(re.escape(name.encode("utf-8")) for name in names)
    return re.compile(rb"(?<![\w.-])(?:" + alternatives + rb")(?![\w.-])", re.I)


def tracked_paths(option):
    result = subprocess.run(
        ["git", "ls-files", option, "--exclude-standard", "-z"] if option == "--others"
        else ["git", "ls-files", option, "-z"],
        cwd=ROOT, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    return {os.fsdecode(name) for name in result.stdout.split(b"\0") if name}


def line_hits(line, secrets, ssh_names):
    reasons = [label for label, pattern in PATTERNS.items() if pattern.search(line)]
    if any(secret in line for secret in secrets):
        reasons.append("local credential")
    if ssh_names and ssh_names.search(line):
        reasons.append("local SSH alias or user")
    if any(hashlib.sha256(name[0].lower()).hexdigest() in PRIVATE_ACCOUNT_HASHES
           for name in ACCOUNT.finditer(line)):
        reasons.append("server account")
    if any(hashlib.sha256(match[0]).hexdigest() == PRIVATE_HOST_PREFIX_HASH
           for match in IP_PREFIX.finditer(line)):
        reasons.append("server IP prefix")
    for match in IP.finditer(line):
        parts = tuple(map(int, match[0].split(b".")))
        if max(parts) > 255:
            continue
        if any(ipaddress.IPv4Address(bytes(parts)) in network for network in INTRANET):
            reasons.append("server IP address")
            break
    return reasons


def check():
    names = sorted(tracked_paths("--others") | tracked_paths("--cached"))
    secrets = secret_values(ROOT)
    ordered_secrets = sorted(secrets, key=len, reverse=True)
    local_ssh = ssh_identifiers()
    scanned = hits = 0
    for name in names:
        path = ROOT / name
        safe_name = os.fsencode(name)
        for secret in ordered_secrets:
            safe_name = safe_name.replace(secret, b"[redacted]")
        shown = os.fsdecode(safe_name)
        try:
            source = BytesIO(os.fsencode(os.readlink(path))) if path.is_symlink() else path.open("rb")
        except FileNotFoundError:
            continue
        scanned += 1
        with source:
            if path.suffix.lower() in {".db", ".sqlite", ".sqlite3"} or source.read(16) == b"SQLite format 3\x00":
                print(f"{shown}:1: SQLite database file")
                hits += 1
                continue
            source.seek(0)
            for number, line in enumerate(source, start=1):
                reasons = line_hits(line, secrets, local_ssh)
                if reasons:
                    print(f"{shown}:{number}: {', '.join(reasons)}")
                    hits += 1
    print(f"Scanned {scanned} public files; {hits} hits.")
    return bool(hits)


if __name__ == "__main__":
    try:
        raise SystemExit(check())
    except (OSError, UnicodeError, subprocess.CalledProcessError):
        raise SystemExit("Unable to complete the public file scan.") from None
