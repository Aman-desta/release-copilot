"""Bearer-token auth for the MCP servers: static client tokens, stored as SHA-256 hashes.

MCP's authorization spec makes an HTTP MCP server an **OAuth 2.1 resource server**: every request carries
``Authorization: Bearer <token>``; a missing or bad token gets ``401`` with a ``WWW-Authenticate`` challenge that
points at the server's **Protected Resource Metadata** (RFC 9728, ``/.well-known/oauth-protected-resource/mcp``);
a valid token without the server's scope gets ``403 insufficient_scope``. The SDK does all of that. It asks us one
question: *who is this token?* That's ``TokenVerifier.verify_token`` (YOUR PART).

Here the tokens are static (issued by ``python -m release_copilot.mcp_servers token new``), which is what internal
service-to-service MCP usually starts with. In production the verifier is the seam to swap: a JWT verifier against
the identity provider's JWKS (Entra ID) checks signature, issuer, audience and expiry instead; nothing else changes.

Scopes: ``evidence:read`` for ``devops-evidence``, ``itsm:write`` for ``itsm``. A token can carry both.
"""

import hashlib
import hmac
import secrets
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

from mcp.server.auth.provider import AccessToken

from release_copilot.config import McpClient

TOKEN_PREFIX = "rcmcp_"  # recognisable in a leaked log or a secret scanner, like GitHub's ghp_


def hash_token(token: str) -> str:
    """The SHA-256 hex digest stored in settings. A fast hash is right here: the token is 256 random bits, not a
    password, so there is nothing to brute-force (slow hashes like bcrypt are for low-entropy secrets)."""
    return hashlib.sha256(token.encode()).hexdigest()


def new_token() -> str:
    return TOKEN_PREFIX + secrets.token_urlsafe(32)


def _utcnow() -> datetime:
    return datetime.now(UTC)


class StaticTokenVerifier:
    """The SDK's ``TokenVerifier`` for the configured clients. ``now`` is injectable for tests."""

    def __init__(self, clients: Sequence[McpClient], *, now: Callable[[], datetime] = _utcnow) -> None:
        self.clients = tuple(clients)
        self.now = now

    async def verify_token(self, token: str) -> AccessToken | None:
        """Who is ``token``? An ``AccessToken`` for the client it belongs to, or None (the SDK answers 401). The
        contract is in tests/test_mcp_servers.py (the ``verify_`` tests).

        1. Hash the presented token with ``hash_token`` and compare it with **every** client's ``token_sha256``
           using ``hmac.compare_digest`` (constant time: ``==`` stops at the first differing character, and the
           time it takes tells an attacker how much of a guess was right).
        2. No match, or an empty token -> None.
        3. A match whose ``expires_at`` is set and not after ``self.now()`` -> None (expired).
        4. Otherwise ``AccessToken(token=token, client_id=..., scopes=list(client.scopes),
           expires_at=<expires_at as int Unix seconds, or None>)``. The SDK checks the server's required scope
           against ``scopes`` itself (403).

        Never log or put the token (or its hash) in an exception.
        """
        if not token:
            return None

        token_hash = hash_token(token)
        matched_client: McpClient | None = None
        for client in self.clients:
            if hmac.compare_digest(token_hash, client.token_sha256):
                matched_client = client

        if matched_client is None:
            return None

        expires_at = matched_client.expires_at
        if expires_at is not None and expires_at <= self.now():
            return None

        return AccessToken(
            token=token,
            client_id=matched_client.client_id,
            scopes=list(matched_client.scopes),
            expires_at=int(expires_at.timestamp()) if expires_at is not None else None,
        )
