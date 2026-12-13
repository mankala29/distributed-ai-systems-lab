# ADR 0002: Measurement definitions

**Status:** accepted for the scaffold.

- TTFT: submission to first actual token, not headers or an empty event.
- End-to-end: submission to terminal completion.
- Cache hit rate: reused eligible input tokens / eligible input tokens.
- Unknown is null (empty in CSV), never zero.
- Predicted and observed cached tokens are separate fields.
- Warm-up requests are logged with `phase=warmup` and excluded from summaries.
- `mock`, `simulation`, `metal` and `cuda` results are never aggregated together.
