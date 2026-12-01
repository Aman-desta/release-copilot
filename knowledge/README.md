# Knowledge base (P3)

Markdown the copilot retrieves and cites as `policy:<doc>#<section>`: the change-management policy, the release
document template and the runbooks. Each file starts with front matter (`id`, `kind`, `title`, optional `version`);
files without it, like this one, are not ingested.

    uv run python -m release_copilot.knowledge ingest     # or: make ingest
    uv run python -m release_copilot.knowledge search "who approves a high risk change"

A section's id is the slug of its heading (`## Database migrations` -> `database-migrations`), so renaming a heading
changes the id that documents and rationales cite. Two headings with the same slug in one file are refused.
