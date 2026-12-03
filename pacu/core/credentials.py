"""Per-module credential isolation and rotation for Pacu.

Historically every Pacu module shared the single credential set stored on the
active ``PacuSession``.  Rotating that shared set (``set_keys`` /
``swap_keys``) changed the credentials out from under every running module, so
a single rotation disconnected all modules at once.

This module provides :class:`ModuleCredentialManager`, which keeps an
independent, thread-safe credential slot per module:

* Each module materializes its own copy of the shared session baseline the
  first time it runs inside a :meth:`ModuleCredentialManager.scope`.
* Rotating a module only atomically swaps that module's snapshot; every other
  module keeps using its previous snapshot.
* Rotation validates the candidate before publishing it and always retains the
  last known-good snapshot.  A failing provider/validator or an invalid
  candidate triggers the fallback path (an optional fallback provider,
  otherwise the retained credential), so a failed rotation never breaks the
  module.
* A module may only read its own slot.  Reading another module's credentials
  raises :class:`CredentialAccessDeniedError` (which is also a
  :class:`PermissionError`).

``Main`` owns a manager instance and runs every module inside a scope, so the
existing module interface (``pacu_main.get_boto3_client(...)`` /
``get_boto3_resource(...)`` / ``key_info()``) automatically picks up the
module's isolated credentials without any module changes.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Union

from pacu.core.lib import PacuException

#: Principal used by Pacu core itself (the boto session layer / admin APIs).
#: It is trusted to read any slot on behalf of the framework.
SYSTEM_PRINCIPAL = "pacu-core"

#: Maximum number of previous snapshots retained per module for rollback/audit.
DEFAULT_MAX_HISTORY = 10

#: Maximum number of rotation audit records kept in memory.
MAX_ROTATION_LOG = 200


class CredentialError(PacuException):
    """Base class for module credential isolation errors."""


class CredentialAccessDeniedError(CredentialError, PermissionError):
    """Raised when a principal reads a module's credentials it does not own.

    Inheriting from :class:`PermissionError` lets callers catch it with the
    standard built-in permission exception as well as with Pacu's exception
    hierarchy.
    """


class CredentialRotationError(CredentialError):
    """Raised when a rotation fails and no usable fallback is available."""


class InvalidCredentialError(CredentialRotationError):
    """Raised when a candidate credential is missing required fields or fails validation."""


# A credential candidate may be a snapshot, a plain mapping (snake_case or
# CamelCase keys), or keyword fields accepted by :meth:`coerce_credential`.
CredentialInput = Union["CredentialSnapshot", Mapping[str, Any], None]
CredentialProvider = Callable[[str], CredentialInput]
CredentialValidator = Callable[["CredentialSnapshot"], None]
ChangeCallback = Callable[[str, "CredentialSnapshot"], None]
Clock = Callable[[], datetime]


def _utcnow() -> datetime:
    return datetime.utcnow()  # noqa: DTZ003 - consistent with pacu.core.models


@dataclass(frozen=True)
class CredentialSnapshot:
    """An immutable, versioned set of AWS credentials for one module."""

    module_name: str
    access_key_id: str
    secret_access_key: str
    session_token: Optional[str] = None
    key_alias: Optional[str] = None
    version: int = 1
    source: str = "manual"
    rotated_at: datetime = field(default_factory=_utcnow)

    def is_valid(self) -> bool:
        """A usable credential needs both an access key id and a secret key."""
        return bool(self.access_key_id and str(self.access_key_id).strip()
                    and self.secret_access_key and str(self.secret_access_key).strip())

    def to_boto_session_kwargs(self) -> Dict[str, Any]:
        """Return the keyword arguments for ``boto3.session.Session``."""
        kwargs: Dict[str, Any] = {
            "aws_access_key_id": str(self.access_key_id).strip(),
            "aws_secret_access_key": str(self.secret_access_key).strip(),
        }
        if self.session_token:
            kwargs["aws_session_token"] = str(self.session_token).strip()
        return kwargs

    def to_camel_case_dict(self) -> Dict[str, Any]:
        """Match the shape of ``AWSKey.get_fields_as_camel_case_dictionary``.

        This lets existing modules that consume ``pacu_main.key_info()`` keep
        working unchanged while seeing the module's own isolated credentials.
        """
        return {
            "UserName": None,
            "RoleName": None,
            "Arn": None,
            "AccountId": None,
            "UserId": None,
            "Roles": None,
            "Groups": None,
            "Policies": None,
            "AccessKeyId": self.access_key_id,
            "SecretAccessKey": self.secret_access_key,
            "SessionToken": self.session_token,
            "KeyAlias": self.key_alias or self.module_name,
            "PermissionsConfirmed": None,
            "Permissions": {"Allow": {}, "Deny": {}},
            "ModuleName": self.module_name,
            "CredentialVersion": self.version,
            "CredentialSource": self.source,
        }

    def redacted_dict(self) -> Dict[str, Any]:
        """Return a logging/debug representation with secret material masked."""
        secret = self.secret_access_key or ""
        masked_secret = "*" * max(len(secret), 4) if secret else None
        token = self.session_token
        return {
            "module_name": self.module_name,
            "access_key_id": self.access_key_id,
            "secret_access_key": masked_secret,
            "session_token": ("*" * 8) if token else None,
            "key_alias": self.key_alias,
            "version": self.version,
            "source": self.source,
            "rotated_at": self.rotated_at.isoformat() if isinstance(self.rotated_at, datetime) else self.rotated_at,
            "valid": self.is_valid(),
        }


# Backwards/intuitive alias for callers that prefer the "CredentialSet" name.
CredentialSet = CredentialSnapshot


@dataclass
class RotationResult:
    """Outcome of a :meth:`ModuleCredentialManager.rotate` call."""

    module_name: str
    success: bool
    current: Optional[CredentialSnapshot]
    previous: Optional[CredentialSnapshot] = None
    used_fallback: bool = False
    error: Optional[str] = None
    attempts: int = 0
    rotated_at: datetime = field(default_factory=_utcnow)

    def __bool__(self) -> bool:
        return self.success

    @property
    def ok(self) -> bool:
        return self.success

    def raise_if_failed(self) -> "RotationResult":
        if not self.success:
            raise CredentialRotationError(
                "Credential rotation for module {!r} failed: {}".format(self.module_name, self.error)
            )
        return self


_CAMEL_TO_SNAKE = {
    "AccessKeyId": "access_key_id",
    "SecretAccessKey": "secret_access_key",
    "SessionToken": "session_token",
    "SecurityToken": "session_token",
    "KeyAlias": "key_alias",
    "KeyAliasName": "key_alias",
}


def coerce_credential(
    value: CredentialInput,
    module_name: str,
    *,
    key_alias: Optional[str] = None,
    version: int = 1,
    source: str = "manual",
    clock: Clock = _utcnow,
) -> CredentialSnapshot:
    """Normalize a snapshot/mapping/fields into a :class:`CredentialSnapshot`.

    Accepts snake_case (``access_key_id``) and AWS-style CamelCase
    (``AccessKeyId``) mappings, matching the data produced by boto/STS and
    Pacu's own ``key_info()`` dictionaries.
    """
    if value is None:
        raise InvalidCredentialError("No credential data supplied for module {!r}".format(module_name))

    if isinstance(value, CredentialSnapshot):
        return replace(
            value,
            module_name=module_name,
            key_alias=key_alias if key_alias is not None else value.key_alias,
            version=version,
            source=source,
            rotated_at=clock(),
        )

    if isinstance(value, Mapping):
        fields: Dict[str, Any] = {}
        for raw_key, raw_value in value.items():
            key = str(raw_key)
            normalized = _CAMEL_TO_SNAKE.get(key, key)
            if normalized in ("access_key_id", "secret_access_key", "session_token", "key_alias"):
                fields[normalized] = raw_value
        access_key_id = fields.get("access_key_id")
        secret_access_key = fields.get("secret_access_key")
        session_token = fields.get("session_token")
        alias = fields.get("key_alias") or key_alias
        return CredentialSnapshot(
            module_name=module_name,
            access_key_id=access_key_id or "",
            secret_access_key=secret_access_key or "",
            session_token=session_token,
            key_alias=alias,
            version=version,
            source=source,
            rotated_at=clock(),
        )

    raise InvalidCredentialError(
        "Unsupported credential type {} for module {!r}".format(type(value).__name__, module_name)
    )


class ModuleCredentialManager:
    """Thread-safe registry of per-module credential slots.

    The manager is intentionally storage-agnostic: the authoritative state is
    the in-memory registry, which makes concurrent module execution safe.  An
    optional ``on_change`` callback can mirror assignments/rotations to a
    database or secret store; persistence failures must not affect the
    in-memory isolation guarantees (the ``Main`` wiring best-effort persists).
    """

    SYSTEM_PRINCIPAL = SYSTEM_PRINCIPAL

    def __init__(
        self,
        baseline: Optional[CredentialSnapshot] = None,
        *,
        max_history: int = DEFAULT_MAX_HISTORY,
        validator: Optional[CredentialValidator] = None,
        on_change: Optional[ChangeCallback] = None,
        clock: Clock = _utcnow,
    ) -> None:
        self._baseline: Optional[CredentialSnapshot] = baseline
        self._credentials: Dict[str, CredentialSnapshot] = {}
        self._history: Dict[str, List[CredentialSnapshot]] = {}
        self._locks: Dict[str, threading.RLock] = {}
        self._registry_lock = threading.RLock()
        self._scope_var: ContextVar[Optional[str]] = ContextVar("pacu_module_credential_scope", default=None)
        self._max_history = max_history
        self._validator = validator
        self._on_change = on_change
        self._clock = clock
        self.rotation_log: List[Dict[str, Any]] = []
        self.last_errors: Dict[str, str] = {}

    # ------------------------------------------------------------------ scope

    @contextmanager
    def scope(self, module_name: str) -> Iterator["ModuleCredentialManager"]:
        """Bind ``module_name`` to the current execution context.

        The binding is a :class:`contextvars.ContextVar`, so each worker
        thread (and each nested ``with`` block) gets its own module identity
        without mutating shared global state.  ``Main.get_boto3_client``
        resolves credentials through the active scope.
        """
        if not module_name:
            raise CredentialError("A module name is required for a credential scope.")
        token = self._scope_var.set(str(module_name))
        try:
            yield self
        finally:
            self._scope_var.reset(token)

    #: Alias for :meth:`scope`.
    def bind(self, module_name: str):
        return self.scope(module_name)

    @property
    def current_module(self) -> Optional[str]:
        """The module bound to the current context, or ``None`` at core level."""
        return self._scope_var.get()

    # ------------------------------------------------------------- locking

    def _module_lock(self, module_name: str) -> threading.RLock:
        with self._registry_lock:
            lock = self._locks.get(module_name)
            if lock is None:
                lock = threading.RLock()
                self._locks[module_name] = lock
            return lock

    def _notify(self, event: str, snapshot: CredentialSnapshot) -> None:
        if self._on_change is None:
            return
        try:
            self._on_change(event, snapshot)
        except Exception:
            # Persistence/audit sinks must never break credential isolation.
            pass

    def _record_log(self, record: Mapping[str, Any]) -> None:
        with self._registry_lock:
            self.rotation_log.append(dict(record))
            if len(self.rotation_log) > MAX_ROTATION_LOG:
                del self.rotation_log[: len(self.rotation_log) - MAX_ROTATION_LOG]

    # ------------------------------------------------------------ baseline

    def set_baseline(self, credential: CredentialInput, *, key_alias: Optional[str] = None) -> CredentialSnapshot:
        """Set the shared session credential used to seed new module slots.

        Existing materialized module slots are intentionally left untouched:
        isolation means a later change to the shared session keys must not
        rewrite credentials a module has already adopted/rotated.
        """
        baseline = coerce_credential(
            credential,
            module_name="__baseline__",
            key_alias=key_alias,
            version=1,
            source="session",
            clock=self._clock,
        )
        self._baseline = baseline
        return baseline

    def get_baseline(self) -> Optional[CredentialSnapshot]:
        return self._baseline

    # --------------------------------------------------------- registration

    def register(
        self,
        module_name: str,
        credential: CredentialInput = None,
        *,
        access_key_id: Optional[str] = None,
        secret_access_key: Optional[str] = None,
        session_token: Optional[str] = None,
        key_alias: Optional[str] = None,
        source: str = "manual",
    ) -> CredentialSnapshot:
        """Create or replace a module's credential slot with explicit values."""
        if not module_name:
            raise CredentialError("A module name is required to register credentials.")
        if credential is None and access_key_id is not None and secret_access_key is not None:
            credential = {
                "access_key_id": access_key_id,
                "secret_access_key": secret_access_key,
                "session_token": session_token,
                "key_alias": key_alias,
            }
        snapshot = coerce_credential(
            credential, module_name, key_alias=key_alias, version=1, source=source, clock=self._clock
        )
        if not snapshot.is_valid():
            raise InvalidCredentialError(
                "Refusing to register invalid credentials for module {!r}: access key id and secret key are required.".format(module_name)
            )
        with self._module_lock(module_name):
            previous = self._credentials.get(module_name)
            if previous is not None:
                snapshot = replace(snapshot, version=previous.version + 1)
                self._history.setdefault(module_name, []).append(previous)
                self._trim_history(module_name)
            self._credentials[module_name] = snapshot
            self.last_errors.pop(module_name, None)
        self._notify("register", snapshot)
        return snapshot

    #: Intuitive aliases for :meth:`register`.
    assign = register
    set_credentials = register
    put_credentials = register

    def ensure(self, module_name: str) -> CredentialSnapshot:
        """Return the module's slot, lazily copying the shared baseline.

        The copied snapshot is independent of the baseline and of every other
        module's slot.  If no baseline exists and the module has no slot,
        :class:`CredentialError` is raised.
        """
        with self._module_lock(module_name):
            existing = self._credentials.get(module_name)
            if existing is not None:
                return existing
            if self._baseline is None or not self._baseline.is_valid():
                raise CredentialError(
                    "No isolated credentials for module {!r} and no shared session baseline is configured.".format(module_name)
                )
            snapshot = replace(
                self._baseline,
                module_name=module_name,
                version=1,
                source="baseline",
                rotated_at=self._clock(),
            )
            self._credentials[module_name] = snapshot
            return snapshot

    def has(self, module_name: str) -> bool:
        with self._registry_lock:
            return module_name in self._credentials

    def module_names(self) -> List[str]:
        with self._registry_lock:
            return sorted(self._credentials.keys())

    def _trim_history(self, module_name: str) -> None:
        history = self._history.get(module_name, [])
        if len(history) > self._max_history:
            del history[: len(history) - self._max_history]

    def history(self, module_name: str) -> List[CredentialSnapshot]:
        with self._module_lock(module_name):
            return list(self._history.get(module_name, []))

    # --------------------------------------------------------------- reads

    def _authorize(self, module_name: str, requester: Optional[str]) -> None:
        principal = requester or self._scope_var.get() or SYSTEM_PRINCIPAL
        if principal != SYSTEM_PRINCIPAL and principal != module_name:
            raise CredentialAccessDeniedError(
                "Module {!r} is not authorized to read the credentials of module {!r}. "
                "Each module may only access its own isolated credential slot.".format(principal, module_name)
            )

    def get_credential(
        self,
        module_name: str,
        *,
        requester: Optional[str] = SYSTEM_PRINCIPAL,
    ) -> Optional[CredentialSnapshot]:
        """Return a module's current snapshot, or ``None`` if it has no slot.

        Access control is enforced: a ``requester`` that is neither the module
        itself nor the trusted system principal gets
        :class:`CredentialAccessDeniedError`.
        """
        if not module_name:
            raise CredentialError("A module name is required to read credentials.")
        self._authorize(module_name, requester)
        with self._module_lock(module_name):
            return self._credentials.get(module_name)

    def read_credential(
        self,
        module_name: Optional[str] = None,
        *,
        requester: Optional[str] = None,
    ) -> CredentialSnapshot:
        """Return the module's credential, applying the ownership ACL.

        When ``module_name`` is omitted the active scope is used.  Inside a
        module scope the requester defaults to that module, so a module always
        reads its own slot.  Missing slots for the owning module are seeded
        from the baseline via :meth:`ensure`.
        """
        name = module_name or self._scope_var.get()
        if not name:
            raise CredentialError(
                "No module context is active and no module name was provided; cannot read module credentials."
            )
        self._authorize(name, requester)
        principal = requester or self._scope_var.get() or SYSTEM_PRINCIPAL
        if principal == name:
            return self.ensure(name)
        snapshot = self.get_credential(name, requester=SYSTEM_PRINCIPAL)
        if snapshot is None:
            raise CredentialError("No credentials registered for module {!r}.".format(name))
        return snapshot

    #: Alias for :meth:`read_credential`.
    read = read_credential

    def current_credential(self) -> CredentialSnapshot:
        """Read the credential of the module bound to the current scope."""
        return self.read_credential()

    def credential_for_boto(self, module_name: Optional[str] = None) -> Optional[CredentialSnapshot]:
        """Resolve the snapshot the boto layer should use.

        An explicit ``module_name`` is treated as a trusted core selection;
        otherwise the active scope's own slot is used (with ACL enforced).
        Returns ``None`` when no isolated slot exists so callers can fall back
        to the legacy shared-session path.
        """
        if module_name:
            return self.get_credential(module_name, requester=SYSTEM_PRINCIPAL)
        if self._scope_var.get():
            return self.read_credential()
        return None

    # ------------------------------------------------------------ rotation

    def _resolve_candidate(
        self,
        module_name: str,
        new_credentials: CredentialInput,
        provider: Optional[CredentialProvider],
    ) -> CredentialSnapshot:
        if new_credentials is not None:
            return coerce_credential(new_credentials, module_name, source="rotation", clock=self._clock)
        if provider is not None:
            produced = provider(module_name)
            return coerce_credential(produced, module_name, source="rotation", clock=self._clock)
        raise CredentialRotationError(
            "No new credential values or rotation provider were supplied for module {!r}.".format(module_name)
        )

    def _validate(self, snapshot: CredentialSnapshot, validator: Optional[CredentialValidator]) -> None:
        if not snapshot.is_valid():
            raise InvalidCredentialError(
                "Candidate credentials for module {!r} are incomplete (access key id and secret key are required).".format(
                    snapshot.module_name
                )
            )
        active_validator = validator if validator is not None else self._validator
        if active_validator is not None:
            active_validator(snapshot)

    def rotate(
        self,
        module_name: str,
        new_credentials: CredentialInput = None,
        *,
        provider: Optional[CredentialProvider] = None,
        validator: Optional[CredentialValidator] = None,
        fallback_provider: Optional[CredentialProvider] = None,
        raise_on_failure: bool = False,
        source: str = "rotation",
    ) -> RotationResult:
        """Rotate one module's credential slot without touching other modules.

        The candidate is obtained and validated outside the per-module lock so a
        slow rotation provider (e.g. an STS/IAM call) does not block unrelated
        modules.  Publication is atomic under the module lock.

        Failure handling (the fallback guarantee):

        1. The primary candidate (explicit values or ``provider``) is
           validated.  Any error is captured.
        2. If the primary failed and ``fallback_provider`` is supplied, it is
           tried and validated.
        3. If no valid candidate exists, the current last-known-good snapshot
           remains in place and the returned :class:`RotationResult` reports
           ``success=False`` with the error.  The module keeps working with
           its previous credentials.  Pass ``raise_on_failure=True`` to raise
           :class:`CredentialRotationError` instead.
        """
        if not module_name:
            raise CredentialError("A module name is required to rotate credentials.")

        errors: List[str] = []
        attempts = 0
        candidate: Optional[CredentialSnapshot] = None
        used_fallback = False

        try:
            candidate = self._resolve_candidate(module_name, new_credentials, provider)
            attempts += 1
            self._validate(candidate, validator)
            candidate = replace(candidate, source=source)
        except Exception as exc:  # noqa: BLE001 - rotation must capture any provider/validation failure
            errors.append("primary rotation failed: {}: {}".format(type(exc).__name__, exc))
            candidate = None

        if candidate is None and fallback_provider is not None:
            try:
                fallback_candidate = self._resolve_candidate(module_name, None, fallback_provider)
                attempts += 1
                self._validate(fallback_candidate, validator)
                candidate = replace(fallback_candidate, source="fallback")
                used_fallback = True
                errors.append("primary rotation failed; fallback provider supplied a valid credential")
            except Exception as exc:  # noqa: BLE001
                errors.append("fallback rotation failed: {}: {}".format(type(exc).__name__, exc))
                candidate = None

        lock = self._module_lock(module_name)
        with lock:
            previous = self._credentials.get(module_name)
            if candidate is not None:
                next_version = (previous.version + 1) if previous is not None else max(candidate.version, 1)
                published = replace(
                    candidate,
                    module_name=module_name,
                    version=next_version,
                    rotated_at=self._clock(),
                )
                if previous is not None:
                    self._history.setdefault(module_name, []).append(previous)
                    self._trim_history(module_name)
                self._credentials[module_name] = published
                self.last_errors.pop(module_name, None)
                result = RotationResult(
                    module_name=module_name,
                    success=True,
                    current=published,
                    previous=previous,
                    used_fallback=used_fallback,
                    error=None,
                    attempts=attempts,
                    rotated_at=published.rotated_at,
                )
                self._record_log({
                    "module_name": module_name,
                    "success": True,
                    "version": published.version,
                    "used_fallback": used_fallback,
                    "source": published.source,
                    "attempts": attempts,
                    "at": published.rotated_at.isoformat(),
                    "errors": errors,
                })
            else:
                error_message = "; ".join(errors) or "rotation produced no valid credential"
                self.last_errors[module_name] = error_message
                result = RotationResult(
                    module_name=module_name,
                    success=False,
                    current=previous,
                    previous=previous,
                    used_fallback=False,
                    error=error_message,
                    attempts=attempts,
                )
                self._record_log({
                    "module_name": module_name,
                    "success": False,
                    "version": previous.version if previous else None,
                    "used_fallback": False,
                    "attempts": attempts,
                    "at": self._clock().isoformat(),
                    "error": error_message,
                })

        if result.success:
            self._notify("rotate", result.current)
        if raise_on_failure and not result.success:
            raise CredentialRotationError(
                "Credential rotation for module {!r} failed: {}".format(module_name, result.error)
            )
        return result

    def rotate_or_raise(self, module_name: str, *args: Any, **kwargs: Any) -> RotationResult:
        """Rotate and raise :class:`CredentialRotationError` on failure."""
        kwargs["raise_on_failure"] = True
        return self.rotate(module_name, *args, **kwargs)

    # ------------------------------------------------------------- status

    def status(self) -> Dict[str, Dict[str, Any]]:
        """Return a redacted, JSON-serializable view of all module slots."""
        with self._registry_lock:
            names = sorted(self._credentials.keys())
        report: Dict[str, Dict[str, Any]] = {}
        for name in names:
            snapshot = self._credentials.get(name)
            if snapshot is None:
                continue
            entry = snapshot.redacted_dict()
            entry["history_versions"] = [item.version for item in self._history.get(name, [])]
            entry["last_error"] = self.last_errors.get(name)
            report[name] = entry
        return report


# ---------------------------------------------------------------------------
# Process-wide convenience singleton (optional; ``Main`` keeps its own manager
# bound to its database).  These helpers are handy for scripts and tests that
# want a shared registry without wiring ``Main``.
# ---------------------------------------------------------------------------

_default_manager: Optional[ModuleCredentialManager] = None
_default_manager_lock = threading.Lock()


def get_default_manager() -> ModuleCredentialManager:
    global _default_manager
    with _default_manager_lock:
        if _default_manager is None:
            _default_manager = ModuleCredentialManager()
        return _default_manager


def reset_default_manager() -> None:
    global _default_manager
    with _default_manager_lock:
        _default_manager = None


def register_module_credentials(module_name: str, credential: CredentialInput = None, **kwargs: Any) -> CredentialSnapshot:
    return get_default_manager().register(module_name, credential, **kwargs)


def rotate_module_credentials(module_name: str, new_credentials: CredentialInput = None, **kwargs: Any) -> RotationResult:
    return get_default_manager().rotate(module_name, new_credentials, **kwargs)


def get_module_credentials(module_name: str, *, requester: Optional[str] = SYSTEM_PRINCIPAL) -> Optional[CredentialSnapshot]:
    return get_default_manager().get_credential(module_name, requester=requester)


# Common aliases so tests/integrations can import the names they expect.
CredentialManager = ModuleCredentialManager
ModuleCredentialStore = ModuleCredentialManager
CredentialStore = ModuleCredentialManager
CredentialIsolationManager = ModuleCredentialManager
