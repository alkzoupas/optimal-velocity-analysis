# Security policy

## Supported version

This proof of concept currently supports only the latest revision on the
default branch. There are no maintained release branches.

## Reporting a vulnerability

Please use GitHub's **Report a vulnerability** private security-advisory flow
for this repository rather than opening a public issue. Include the affected
revision, reproduction steps, impact, and any suggested mitigation. If private
reporting is not enabled, open a minimal issue asking the maintainer to enable
it without including exploit details or private telemetry.

## Scope and deployment assumptions

The demo server is designed for local use and binds to `127.0.0.1` by default.
It is not an authenticated multi-user service. Passing `--host 0.0.0.0` or
another non-loopback address deliberately exposes upload and analysis
functionality to the local network and should be done only on a trusted
network. In that mode the loopback Host/Origin guard is disabled by design;
request-size limits and input validation are not substitutes for authentication
or production hardening.

Uploaded telemetry and video can contain highly sensitive location and device
metadata. Generated lap data and clips persist under ignored `demo/.runtime/`
until removed; ignored means "not normally staged by Git," not encrypted or
securely erased. Stop the server and delete that directory when the analysis is
no longer needed. Do not publish raw reproductions; use synthetic or sanitized
data.
