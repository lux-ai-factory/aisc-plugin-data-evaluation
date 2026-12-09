# Migration note — aisc-plugin-data-evaluation (v1.3.0 → v1.4.0)

Base branch `integration/int-01-frozen-unified-app` @ `7fa8333`; this branch: `migration/v1.3.0-to-v1.4.0` (not pushed).
Authoritative guide: `aisc/docs/migrations/v1.3.0-to-v1.4.0.md` (plugin-interface 0.3.0→0.10.0, plugin-manager 0.3.0→0.7.0; `input_providers` removed; slots via `@evaluation_input`; adapter ABI with source/reader/translator; an endpoint = an address source + a translator).

## What changes affect this plugin
None breaking: declarative inputs already; no removed-API usage.

## Code change needed?
No functional change. Floor bumped.

## Steps taken on this branch
- Bumped `aisc-plugin-interface>=0.10.0`.

## Verify
`pytest tests -q` (comment-only change; suite runs).

