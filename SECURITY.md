# Security Policy

## Reporting a vulnerability

Do not open a public issue for security problems. Report them privately through
GitHub's [private vulnerability reporting](https://github.com/ChristophJP5/whatsapp-voice-transcriber/security/advisories/new).

Please include:

- what the issue is and what an attacker could do with it,
- steps to reproduce,
- affected commit or version.

You can expect an acknowledgement within a few days.

## Scope

This project runs locally on your machine. Security-relevant areas include:

- leaking WhatsApp session data from `.wa-session/`,
- leaking phone numbers or message contents into logs, error messages, or temp
  files,
- command injection through config values, file paths, or external binaries,
- remote content downloaded by `run_install_deep_filter.sh`.

## Supported versions

Only the latest commit on `main` receives fixes.
