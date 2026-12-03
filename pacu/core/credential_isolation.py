"""Alias module for :mod:`pacu.core.credentials`.

Re-exports the per-module credential isolation and rotation API under the
``credential_isolation`` naming.
"""

from pacu.core.credentials import (  # noqa: F401
    DEFAULT_MAX_HISTORY,
    MAX_ROTATION_LOG,
    SYSTEM_PRINCIPAL,
    CredentialAccessDeniedError,
    CredentialError,
    CredentialRotationError,
    CredentialSnapshot,
    CredentialSet,
    CredentialIsolationManager,
    InvalidCredentialError,
    ModuleCredentialManager,
    RotationResult,
    coerce_credential,
)

CredentialManager = ModuleCredentialManager
