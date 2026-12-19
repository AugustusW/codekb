# FAQ

- [How much does CodeKB cost to run?](#how-much-does-codekb-cost-to-run)
- [Can I estimate summarization cost before indexing?](#can-i-estimate-summarization-cost-before-indexing)
- [How large a codebase can it handle, and how big should the container be?](#how-large-a-codebase-can-it-handle-and-how-big-should-the-container-be)
- [Can several people share one instance?](#can-several-people-share-one-instance)
- [How do I analyze a private repository?](#how-do-i-analyze-a-private-repository)
- [My repository changed. Do I have to analyze it again?](#my-repository-changed-do-i-have-to-analyze-it-again)
- [How do exclusion patterns work?](#how-do-exclusion-patterns-work)
- [What data does CodeKB store, and where?](#what-data-does-codekb-store-and-where)
- [Will my spaces still work after an upgrade?](#will-my-spaces-still-work-after-an-upgrade)
- [How do I turn on debug logging?](#how-do-i-turn-on-debug-logging)
- [Can I run CodeKB without Docker?](#can-i-run-codekb-without-docker)

### How much does CodeKB cost to run?

You pay for the AWS services it uses. Per analysis, the main cost is Amazon
Bedrock, mostly for summarization. After each analysis the space shows its token
usage per operation, with a link to
[Bedrock pricing](https://aws.amazon.com/bedrock/pricing/).

To spend less on Bedrock, choose a cheaper model (Claude Sonnet costs less than
Opus) or use the analysis option that skips components with low business
relevance. `CODEKB_SUMMARIZATION_CONCURRENCY` changes speed, not cost.

The CDK deployment also has continuous infrastructure costs; see
[Deploying to AWS → Cost](deployment.md#cost). Storage cost depends on source
size, vector count, object versions, access logs and retention.

### Can I estimate summarization cost before indexing?

From `backend/` with the [development dependencies](development.md#running-the-tests)
installed, run this on a local checkout. It calls no AWS services and creates no space.

```bash
uv run python -m src.estimate /path/to/checkout --tokens-per-description 130 --usd-per-million 3 15
```

The numbers are examples. Set the average output tokens per description (including
JSON overhead) and the input and output rates in USD per million tokens for your
model and region. Omit `--usd-per-million` for token estimates alone.

The JSON report covers **first-index function summaries**. CodeKB parses the
checkout, builds the call graph and packs prompts with the configured input
budget. It approximates input at two tokens per whitespace-delimited word,
including instructions on every request. CodeKB sizes prompts with the same
approximation. The figure runs low, because source travels inside JSON, where
indentation and escapes add characters without adding words. To derive input from
characters instead, pass `--chars-per-token` with a ratio for your model.

Calibrate against the `summarize.call` events of a similar run:

| Option | Value |
|---|---|
| `--tokens-per-description` | sum of `output_tokens` / sum of `descriptions` |
| `--chars-per-token` | (sum of `input_chars` + number of calls × `instruction_characters_per_request`) / sum of `input_tokens` |
| `--descriptions-per-function` | sum of `descriptions` / **Vectors** on the space page (functions summarized) |

`input_chars` leaves out the fixed instructions, so add them back with
`instruction_characters_per_request` from the report. Without them the ratio comes
out far too low when prompts are small, and the estimate far too high.

These events are logged at `INFO`, so set `CODEKB_LOG_LEVEL=INFO` before the run. An
OTLP log backend receives every field. With `OTEL_LOGS_EXPORTER=none` the text line
for each call shows only the input characters and the number of descriptions. Take
the token totals from **Token consumption** on the space page instead.

The simulation assumes English, serial calls, all functions eligible, and a
complete first response. It substitutes fixed-length descriptions for cached
functions and counts one description per function. Real runs return more. CodeKB
runs up to `summarization.concurrency` calls at once (40 by default), and functions
at the same depth that share callees can then describe them more than once. Models
can also describe functions they were not asked about.
`--descriptions-per-function` scales output for both. Retries and real description
lengths also change the totals. Cyclic calls can give different depth assignments
between runs. Set `PYTHONHASHSEED=42` when comparing scenarios on the same checkout
and Python version.

As a reference point, one CodeKB 1.2.1 run over 1,839 Python and JavaScript functions
with Claude Opus 5.5 at concurrency 8 made 347 requests against 345 estimated. It
measured 2.46 characters per token, 128 output tokens per description and 1.26
descriptions per function. With that description length, the two-tokens-per-word
default gave 56% of the actual input tokens. Other models, languages and concurrency
settings will differ.

Check `skipped_files` (recognized unsupported languages), `unparsed_files`
(failed reads or parses) and `files_with_defects` (parser diagnostics) for
coverage gaps. Files excluded by patterns or beyond the scan limit are
outside those counts. `floored_requests`
counts requests that needed reduced context, and `requests_over_output_limit`
flags potential truncation and retries. Business context, embeddings, guardrails,
overviews, chat and infrastructure are outside the estimate.

### How large a codebase can it handle, and how big should the container be?

An analysis reads at most 10,000 eligible source files and skips the rest, so
analyze focused repositories. Runtime depends mainly on parsed component count,
model latency, Bedrock quota and `CODEKB_SUMMARIZATION_CONCURRENCY`; measure a
representative repository in your account rather than relying on a fixed estimate.

Analysis holds the component catalog and working tree in memory and on disk. Size
one analysis from its measured peak memory and disk use, then multiply by the
number of concurrent jobs you allow and leave headroom for the API and cache. More
vCPUs help when summarization concurrency is high.

### Can several people share one instance?

Yes, with sign-in on: use the [CDK deployment](deployment.md). Each user then
sees the spaces their Git access allows
([space authorization](security.md#space-authorization)). Analyses share the
instance's CPU, memory and Bedrock quota, so several large ones at once slow each
other down.

### How do I analyze a private repository?

Save a personal access token on the **Git credentials** page, then create the
space from the repository's normal HTTPS URL. CodeKB encrypts the token and uses
it to clone; it is never put in the URL or the stored source archive. Use a
read-only token limited to the repositories you need.

When you create a space, CodeKB asks the provider whether the repository is
public or private. If it can't tell, creation fails: 400 for an unsupported host
or a rejected token, 503 if the provider is unreachable or rate-limiting (retry).

### My repository changed. Do I have to analyze it again?

No. For a Git space, click **Refresh space**. CodeKB clones the latest commit,
finds the added, changed and removed files, and re-analyzes only those. Zip spaces
can't be refreshed; upload the new archive as a new space.

### How do exclusion patterns work?

CodeKB skips files matching the built-in patterns in `default.yaml` (tests, build
output, dependencies, AI-agent folders) plus `CODEKB_EXCLUDE_PATTERNS_EXTRA`. The
**Settings** page shows the current list.

A space keeps the patterns it was created with, and every refresh uses them. So a
new pattern, or a release with different defaults, affects new spaces only. To
apply the current patterns to an existing repository, delete the space and create
it again. CodeKB asks you to confirm before refreshing a space whose patterns
differ from the current ones.

### What data does CodeKB store, and where?

Persistent data is in your AWS account. The S3 bucket holds knowledge bases,
archives of the analyzed source, generated overviews and saved Git tokens. S3
Vectors holds embeddings of component summaries. CodeKB also keeps temporary
working trees and an extracted-source cache under `/tmp/codekb` on the host or
container disk.

A completed space deletion removes its live S3 objects and vectors. In a
CDK-created, versioned bucket, older object versions remain until the lifecycle
policy expires them. See [Decommissioning](security.md#decommissioning) for complete removal.

### Will my spaces still work after an upgrade?

Usually, yes. Upgrades don't modify stored spaces. If a space made by a much older
version fails to load, refresh it (Git spaces) or upload it again (zip spaces).

### How do I turn on debug logging?

Set `CODEKB_LOG_LEVEL=DEBUG`. It adds payload dumps truncated to
`CODEKB_LOG_PAYLOAD_MAX` characters (4,000 by default). For AWS SDK and HTTP
request traces as well, also set `CODEKB_THIRD_PARTY_LOG_LEVEL=DEBUG`.
Setting the limit to `0` can record complete prompts, responses and analyzed source.
Use DEBUG briefly, restrict access to the logs, and restore the previous level.
See [Configuration → Logs](configuration.md#logs) for where logs go.

### Can I run CodeKB without Docker?

For development: `./scripts/run.sh` runs the backend and the Web UI from source
(see [Development](development.md)). Otherwise use the image, which pins the Python
version, the parser libraries and the built UI.
