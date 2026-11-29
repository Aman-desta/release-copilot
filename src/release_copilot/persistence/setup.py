"""``python -m release_copilot.persistence.setup``: create LangGraph's tables (checkpoints, memory store) (``make migrate`` runs it).

Loads only the database settings: migrating needs no LLM key or integration credentials.
"""

import asyncio

from release_copilot.config import load_database_settings
from release_copilot.persistence.postgres import setup_checkpointer

if __name__ == "__main__":
    asyncio.run(setup_checkpointer(load_database_settings()))
    print("checkpoint and memory store tables are up to date")
