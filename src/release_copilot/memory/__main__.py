"""``python -m release_copilot.memory``: the admin CLI for long-term memory (P2).

    uv run python -m release_copilot.memory list [--service payments-api]
    uv run python -m release_copilot.memory forget <key> [--service payments-api]
    uv run python -m release_copilot.memory prune [--service payments-api]
    uv run python -m release_copilot.memory bootstrap [--service payments-api]   # learn from past failed changes

``bootstrap`` reads the service's closed, unsuccessful change requests from ServiceNow and asks the writer model for
one lesson each; a change already learned from is skipped without a model call, so running it twice is safe.
``forget`` deletes a lesson for good: the provenance ledger remembers its change, so bootstrap won't bring it back.
"""

import argparse
import asyncio

from release_copilot.approvals.flow import utc_now
from release_copilot.config import get_settings
from release_copilot.guard.injection import injection_classifier
from release_copilot.llm import get_chat_model, get_embeddings
from release_copilot.memory.learn import bootstrap
from release_copilot.memory.store import forget, list_lessons, prune
from release_copilot.persistence.postgres import open_persistence
from release_copilot.risk.policy import load_policy
from release_copilot.tools.toolbox import Toolbox


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m release_copilot.memory", description="Long-term memory admin.")
    parser.add_argument("command", choices=("list", "forget", "prune", "bootstrap"))
    parser.add_argument("key", nargs="?", help="forget: the lesson's key (memory:<key> without the prefix)")
    parser.add_argument("--service", default="payments-api")
    args = parser.parse_args()
    if args.command == "forget" and not args.key:
        parser.error("forget needs the lesson's key")
    if args.key and args.key.startswith("memory:"):
        args.key = args.key.removeprefix("memory:")
    return args


async def main() -> None:
    args = _args()
    settings = get_settings()
    policy = load_policy().memory
    async with open_persistence(settings, embeddings=get_embeddings()) as p:
        if args.command == "list":
            lessons = await list_lessons(p.store, args.service)
            now = utc_now()
            for lesson in lessons:
                print(f"{lesson.id}  seen {lesson.seen}x, weight {lesson.weight(now, policy.half_life_days):.2f}, from {', '.join(lesson.sources)}")
                print(f"    {lesson.summary}  (applies when: {lesson.trigger})")
            print(f"{len(lessons)} lesson(s) for {args.service}")
        elif args.command == "forget":
            print(f"forgot memory:{args.key}" if await forget(p.store, args.service, args.key) else f"no lesson memory:{args.key} for {args.service}")
        elif args.command == "prune":
            removed = await prune(p.store, args.service, policy, utc_now())
            print(f"pruned {len(removed)} lesson(s): {', '.join(removed) or '-'}")
        else:
            async with Toolbox.from_settings(settings, classifier=injection_classifier(settings.guard)) as box:
                results = await bootstrap(p.store, box.servicenow, get_chat_model("writer"), service=args.service, policy=policy, now=utc_now(), sanitizer=box.sanitizer)
            for r in results:
                print(f"{r.source_cr}: {r.status}: {r.reason}")
            print(f"{len(results)} failed change(s) read for {args.service}")


if __name__ == "__main__":
    asyncio.run(main())
