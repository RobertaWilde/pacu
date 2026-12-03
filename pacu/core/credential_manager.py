"""Convenience import path for the per-module credential manager.

The implementation lives in :mod:`pacu.core.credentials`; this module re-exports
the public API so integrations/tests can import from either location:

    from pacu.core.credentials import ModuleCredentialManager
    from pacu.core.credential_manager import CredentialManager
"""

from pacu.core.credentials import (  # noqa: F401
    DEFAULT_MAX_HISTORY,
    MAX_ROTATION_LOG,
    SYSTEM_PRINCIPAL,
    CredentialAccessDeniedError,
    CredentialError,
    CredentialInput,
    CredentialManager,
    CredentialProvider,
    CredentialRotationError,
    CredentialSnapshot,
    CredentialSet,
    CredentialStore,
    CredentialValidator,
    CredentialIsolationManager,
    InvalidCredentialError,
    ModuleCredentialManager,
    ModuleCredentialStore,
    RotationResult,
    coerce_credential,
    get_default_manager,
    get_module_credentials,
    register_module_credentials,
    reset_default_manager,
    rotate_module_credentials,
)
