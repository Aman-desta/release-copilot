"""Spec for ``release_copilot.config`` (story F2). These tests describe the contract; make them pass."""

import pytest
from pydantic import ValidationError

from release_copilot.config import Settings, SettingsError, get_settings, load_settings
from tests.conftest import SECRETS


@pytest.fixture
def env(app_env):
    return app_env


def load() -> Settings:
    return Settings(_env_file=None)  # tests must not depend on a developer's .env


def test_nested_settings_load_from_env(env):
    s = load()
    assert s.env == "local"
    assert s.db_schema == "copilot"  # default
    assert str(s.jira.base_url).rstrip("/") == "http://localhost:9100/jira"
    assert s.jira.api_token.get_secret_value() == "jira-tok"
    assert s.azure.client_secret.get_secret_value() == "az-secret"
    assert s.github.owner == "acme-fin" and s.sonar.project_key == "payments-api"
    assert s.notify.slack_webhook_url is None  # webhooks are optional


def test_secrets_never_appear_in_repr_or_dumps(env):
    s = load()
    rendered = " ".join([repr(s), str(s), s.model_dump_json(), str(s.model_dump())])
    for secret in SECRETS:
        assert secret not in rendered, secret


def test_missing_required_secret_fails_fast(env):
    env.delenv("RELEASE_COPILOT_GITHUB__TOKEN")
    with pytest.raises(ValidationError, match="token"):
        load()


def test_database_url_must_use_psycopg3_driver(env):
    env.setenv("RELEASE_COPILOT_DATABASE_URL", "postgresql://copilot_app:app-pw@localhost:5432/release_copilot")
    with pytest.raises(ValidationError, match="postgresql\\+psycopg"):
        load()


def test_libpq_conninfo_for_langgraph(env):
    # SQLAlchemy/Alembic want "postgresql+psycopg://"; psycopg and the LangGraph checkpointer want plain libpq.
    assert load().database_conninfo() == "postgresql://copilot_app:app-pw@localhost:5432/release_copilot"


def test_prod_refuses_superuser_connections(env):
    env.setenv("RELEASE_COPILOT_ENV", "prod")
    env.setenv("RELEASE_COPILOT_DATABASE_URL", "postgresql+psycopg://postgres:pw@db:5432/release_copilot")
    with pytest.raises(ValidationError, match="superuser"):
        load()


def test_get_settings_is_cached(env):
    assert get_settings() is get_settings()


def test_load_errors_never_contain_secrets(env):
    env.setenv("RELEASE_COPILOT_DATABASE_URL", "postgresql://copilot_app:app-pw@localhost:5432/release_copilot")
    env.delenv("RELEASE_COPILOT_JIRA__EMAIL")
    with pytest.raises(SettingsError) as info:
        load_settings(_env_file=None)
    err = info.value
    assert "database_url" in str(err) and "jira.email" in str(err)  # every problem is reported at once
    assert err.__cause__ is None and err.__suppress_context__  # the raw ValidationError is not chained
    for secret in SECRETS:
        assert secret not in str(err)


def test_schema_name_must_be_a_plain_identifier(env):
    env.setenv("RELEASE_COPILOT_DB_SCHEMA", 'x"; DROP TABLE t; --')
    with pytest.raises(ValidationError, match="db_schema"):
        load()


def test_integration_urls_are_validated_at_startup(env):
    env.setenv("RELEASE_COPILOT_JIRA__BASE_URL", "htp//oops")
    with pytest.raises(ValidationError, match="jira.base_url"):
        load()


@pytest.fixture
def prod(env):
    env.setenv("RELEASE_COPILOT_ENV", "prod")
    env.setenv("RELEASE_COPILOT_DATABASE_URL", "postgresql+psycopg://copilot_app:app-pw@db:5432/release_copilot?sslmode=verify-full")
    for key in ("JIRA__BASE_URL", "GITHUB__BASE_URL", "AZURE__AUTHORITY_URL", "AZURE__MANAGEMENT_URL", "SONAR__BASE_URL", "SERVICENOW__BASE_URL"):
        env.setenv(f"RELEASE_COPILOT_{key}", "https://example.test/api")
    env.setenv("RELEASE_COPILOT_NOTIFY__TEAMS_WEBHOOK_URL", "https://example.test/hook/teams-hook-secret")
    return env


def test_prod_accepts_a_hardened_config(prod):
    assert load().env == "prod"


def test_prod_requires_tls_to_the_database(prod):
    prod.setenv("RELEASE_COPILOT_DATABASE_URL", "postgresql+psycopg://copilot_app:app-pw@db:5432/release_copilot")
    with pytest.raises(ValidationError, match="sslmode"):
        load()


def test_prod_requires_https_integrations(prod):
    prod.setenv("RELEASE_COPILOT_JIRA__BASE_URL", "http://jira.internal")
    prod.setenv("RELEASE_COPILOT_NOTIFY__TEAMS_WEBHOOK_URL", "http://hooks.internal/teams-hook-secret")
    with pytest.raises(ValidationError, match="jira.base_url, notify.teams_webhook_url") as info:
        load()
    assert "teams-hook-secret" not in str(info.value)


# --- make migrate loads only the database settings (no LLM key, no integration credentials) -----------------


@pytest.fixture
def db_only_env(env):
    """BASE_ENV minus everything but the database: what a machine that only runs migrations has."""
    import os

    for key in [k for k in os.environ if k.startswith("RELEASE_COPILOT_")]:
        if key not in ("RELEASE_COPILOT_DATABASE_URL", "RELEASE_COPILOT_DB_SCHEMA", "RELEASE_COPILOT_ENV"):
            env.delenv(key)
    return env


def test_database_settings_need_no_llm_key_or_integrations(db_only_env):
    from release_copilot.config import load_database_settings

    db = load_database_settings(_env_file=None)
    assert db.db_schema == "copilot"
    assert db.database_conninfo() == "postgresql://copilot_app:app-pw@localhost:5432/release_copilot"
    with pytest.raises(SettingsError, match="openai_api_key|jira"):
        load_settings(_env_file=None)  # the full settings still demand them


def test_database_settings_keep_the_production_database_rules(db_only_env):
    from release_copilot.config import load_database_settings

    db_only_env.setenv("RELEASE_COPILOT_ENV", "prod")
    db_only_env.setenv("RELEASE_COPILOT_DATABASE_URL", "postgresql+psycopg://postgres:pw@db:5432/release_copilot")
    with pytest.raises(SettingsError, match="superuser"):
        load_database_settings(_env_file=None)


def test_migrate_entry_points_do_not_load_the_full_settings():
    """Alembic's env and the checkpoint setup must not call get_settings(): that would demand an LLM key again."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for path in (root / "migrations/env.py", root / "src/release_copilot/persistence/setup.py"):
        text = path.read_text()
        assert "get_settings" not in text and "load_database_settings" in text, path
