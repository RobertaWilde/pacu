"""Alias module for :mod:`pacu.core.credentials`.

The per-module credential isolation implementation lives in
:mod:`pacu.core.credentials`; this module re-exports its public API under the
``module_credentials`` naming for callers/tests that prefer that path.
"""

from pacu.core.credentials import (  # noqa: F401
    SYSTEM_PRINCIPAL,
    CredentialAccessDeniedError,
    CredentialError,
    CredentialRotationError,
    CredentialSnapshot,
    CredentialSet,
    InvalidCredentialError,
    ModuleCredentialManager,
    RotationResult,
    coerce_credential,
    get_default_manager,
    get_module_credentials,
    register_module_credentials,
    reset_default_manager,
    rotate_module_credentials,
)

CredentialManager = ModuleCredentialManager
ModuleCredentialStore = ModuleCredentialManager
