"""``python -m release_copilot.knowledge``: ingest the knowledge base, or try a query against it (P3).

    uv run python -m release_copilot.knowledge ingest [--dir knowledge]
    uv run python -m release_copilot.knowledge search "who approves a high risk change" [--kind policy] [-k 3]

``ingest`` embeds only the documents whose file changed since the last run, and removes the ones whose file is
gone. ``search`` prints each section's id, its fused score and its rank in each search: what to look at when a
section you expected is missing.
"""

import argparse
import asyncio
from pathlib import Path

from release_copilot.config import get_settings
from release_copilot.knowledge.ingest import ingest_directory
from release_copilot.knowledge.search import hybrid_search
from release_copilot.llm import get_embeddings
from release_copilot.persistence.postgres import open_persistence
from release_copilot.risk.policy import load_policy


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m release_copilot.knowledge", description="Policy and template RAG.")
    parser.add_argument("command", choices=("ingest", "search"))
    parser.add_argument("query", nargs="?", help="search: the question")
    parser.add_argument("--dir", type=Path, default=Path("knowledge"), help="ingest: the knowledge directory")
    parser.add_argument("--kind", choices=("policy", "template", "runbook"), action="append", help="search: only these kinds")
    parser.add_argument("-k", type=int, default=3)
    args = parser.parse_args()
    if args.command == "search" and not args.query:
        parser.error("search needs a query")
    return args


async def main() -> None:
    args = _args()
    policy = load_policy().knowledge
    async with open_persistence(get_settings(), embeddings=get_embeddings()) as p:
        if args.command == "ingest":
            reports = await ingest_directory(p.knowledge, args.dir)
            for r in reports:
                print(f"{r.action:9} {r.doc} ({r.chunks} chunk(s)) {r.path}")
            print(f"{len(reports)} document(s) from {args.dir}")
        else:
            for s in await hybrid_search(p.knowledge, args.query, k=args.k, kinds=args.kind, pool=policy.pool, rrf_k=policy.rrf_k):
                print(f"{s.score:.4f}  [{s.id}]  text #{s.text_rank or '-'}, vector #{s.vector_rank or '-'}")
                print(f"        {s.heading}")


if __name__ == "__main__":
    asyncio.run(main())
