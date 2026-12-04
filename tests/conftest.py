"""Route tests run as one signed-in owner unless they opt out.

Every user-data route depends on `require_identity` (app/auth.py, ADR-0002).
Most route tests are about something else -- signing, background jobs, the
x-api-key -- so they run as OWNER. The tests that are about authentication
(test_podcast_supabase_auth.py, test_user_data_auth.py) remove this override
and go through real token verification. The podcast entitlement gate is let
through the same way, except in test_podcast_entitlement.py.
"""

from __future__ import annotations

import pytest

from app.auth import Identity
from app.main import app, require_identity, require_podcast_entitlement

OWNER = "3f1c2a9e-6b7d-4e1a-9c2f-0d5e8b7a6c41"
OTHER_USER = "0b6f3e1d-2c4a-4f5b-8e9d-7a1c3b5d9e20"


@pytest.fixture(autouse=True)
def _signed_in_as_owner():
    app.dependency_overrides[require_identity] = lambda: Identity(user_id=OWNER)
    # Likewise the podcast entitlement gate: only test_podcast_entitlement.py is
    # about it, and it removes this override.
    app.dependency_overrides[require_podcast_entitlement] = lambda: None
    yield
    app.dependency_overrides.pop(require_identity, None)
    app.dependency_overrides.pop(require_podcast_entitlement, None)
