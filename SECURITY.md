# 🔒 Security policy

## Supported versions

| Version | Supported |
|---|---|
| 1.x | ✅ |
| < 1.0 (prototype) | ❌ |

## Reporting a vulnerability

Please **do not open a public issue**. Use
[GitHub private vulnerability reporting](https://github.com/DmytroPalahin/phishing-email-detection-system/security/advisories/new)
or email **dmytro.palahin@gmail.com** with steps to reproduce. You will get an
acknowledgement within 72 hours and a fix or mitigation plan within 14 days.

## Threat model highlights

| Risk | Mitigation |
|---|---|
| Malicious model artifact (pickle → code execution) | SHA-256 verified **before** unpickling; digest pinned out-of-band via `PHISHGUARD_MODEL_SHA256` (ADR-0004) |
| Oversized / pathological emails (DoS) | request size limit (413), per-email truncation, bounded URL extraction, batch size limit |
| Contacting attacker infrastructure | URL analysis is purely lexical: no DNS, no HTTP fetch |
| Credential leakage | API key via env/secret only, constant-time comparison; no secrets in images or manifests |
| Container breakout surface | non-root UID, read-only root FS, all capabilities dropped, seccomp `RuntimeDefault`, NetworkPolicy |
| Supply chain | `uv.lock` pinning, Dependabot, image SBOM + provenance on release |
| Evasion of the classifier | defence in depth: rules for header/attachment/URL tricks, semantic kNN second opinion, human review of `suspicious` |

PhishGuard is a detection aid. Do not use it as the only control on a mail flow.
