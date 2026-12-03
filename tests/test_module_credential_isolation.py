"""Acceptance tests for per-module credential isolation and rotation.

These tests encode the task's acceptance criteria:

* Three modules run concurrently sharing one baseline credential set; rotating
  a single module's credentials never changes what the other two modules read.
* A module that tries to read another module's credentials gets an error
  (``CredentialAccessDeniedError`` / ``PermissionError``).
* A failed rotation falls back to the last known-good credential (and an
  optional fallback provider), so the module keeps working.
* The existing module interface (``pacu_main.get_boto3_client`` /
  ``key_info``) keeps working and transparently uses the active module's slot.
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from pacu.core.credentials import (
    CredentialAccessDeniedError,
    CredentialRotationError,
    CredentialSnapshot,
    ModuleCredentialManager,
    RotationResult,
    SYSTEM_PRINCIPAL,
)
from pacu.core.models import ModuleCredential


BASELINE = CredentialSnapshot(
    module_name="baseline",
    access_key_id="AKIA_SHARED_BASELINE",
    secret_access_key="shared-secret",
    session_token="shared-token",
    key_alias="shared",
    source="session",
)

MODULE_A = "module_alpha"
MODULE_B = "module_beta"
MODULE_C = "module_gamma"


def make_snapshot(module_name: str, access_key_id: str, secret: str = None) -> CredentialSnapshot:
    return CredentialSnapshot(
        module_name=module_name,
        access_key_id=access_key_id,
        secret_access_key=secret or "secret-for-" + module_name,
        session_token="token-for-" + module_name,
        key_alias=module_name,
    )


# ---------------------------------------------------------------------------
# Core manager: concurrent isolation
# ---------------------------------------------------------------------------


def test_three_modules_concurrent_single_rotation_does_not_affect_others():
    """Three modules sample credentials concurrently while A is rotated."""
    manager = ModuleCredentialManager(baseline=BASELINE)
    for name in (MODULE_A, MODULE_B, MODULE_C):
        manager.ensure(name)

    start = threading.Barrier(4)
    stop = threading.Event()
    observations = {MODULE_A: [], MODULE_B: [], MODULE_C: []}
    errors = []

    def worker(name: str) -> None:
        try:
            with manager.scope(name):
                start.wait(timeout=5)
                while not stop.is_set():
                    snapshot = manager.current_credential()
                    observations[name].append(snapshot.access_key_id)
                    time.sleep(0.0005)
        except Exception as exc:  # pragma: no cover - reported via assertion
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(name,), name="cred-worker-" + name)
               for name in (MODULE_A, MODULE_B, MODULE_C)]
    for thread in threads:
        thread.start()

    start.wait(timeout=5)
    time.sleep(0.05)  # let all three modules sample the shared baseline

    # Rotate only module A, twice, with distinct new credentials.
    first = manager.rotate(MODULE_A, {
        "AccessKeyId": "AKIA_ALPHA_ROTATED_1",
        "SecretAccessKey": "alpha-new-secret-1",
        "SessionToken": "alpha-new-token-1",
    })
    assert first.success is True
    assert first.current.access_key_id == "AKIA_ALPHA_ROTATED_1"

    time.sleep(0.05)
    second = manager.rotate(MODULE_A, make_snapshot(MODULE_A, "AKIA_ALPHA_ROTATED_2"))
    assert second.success is True
    assert second.current.access_key_id == "AKIA_ALPHA_ROTATED_2"

    time.sleep(0.05)
    stop.set()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()

    assert errors == [], errors

    # Final state: only A changed; B and C still hold the shared baseline.
    assert manager.get_credential(MODULE_A, requester=SYSTEM_PRINCIPAL).access_key_id == "AKIA_ALPHA_ROTATED_2"
    assert manager.get_credential(MODULE_B, requester=SYSTEM_PRINCIPAL).access_key_id == BASELINE.access_key_id
    assert manager.get_credential(MODULE_C, requester=SYSTEM_PRINCIPAL).access_key_id == BASELINE.access_key_id

    # B and C never, at any observed instant, saw A's rotated credentials.
    assert observations[MODULE_B], "module B never sampled credentials"
    assert observations[MODULE_C], "module C never sampled credentials"
    assert set(observations[MODULE_B]) == {BASELINE.access_key_id}
    assert set(observations[MODULE_C]) == {BASELINE.access_key_id}

    # A observed both the baseline (before rotation) and its rotated keys.
    assert BASELINE.access_key_id in observations[MODULE_A]
    assert "AKIA_ALPHA_ROTATED_1" in observations[MODULE_A] or "AKIA_ALPHA_ROTATED_2" in observations[MODULE_A]
    assert "AKIA_ALPHA_ROTATED_2" in observations[MODULE_A]

    # The boto kwargs each module would build stay independently correct.
    assert manager.read_credential(MODULE_B).to_boto_session_kwargs()["aws_access_key_id"] == BASELINE.access_key_id
    assert manager.read_credential(MODULE_C).to_boto_session_kwargs()["aws_access_key_id"] == BASELINE.access_key_id
    assert manager.read_credential(MODULE_A).to_boto_session_kwargs()["aws_access_key_id"] == "AKIA_ALPHA_ROTATED_2"


def test_concurrent_rotations_of_distinct_modules_are_independent_and_consistent():
    """Rotate each of three modules from its own thread concurrently."""
    manager = ModuleCredentialManager(baseline=BASELINE)
    names = (MODULE_A, MODULE_B, MODULE_C)
    for name in names:
        manager.ensure(name)

    errors = []
    iterations = 40

    def rotator(name: str) -> None:
        try:
            for version in range(1, iterations + 1):
                result = manager.rotate(name, make_snapshot(name, "AKIA_{}_{:03d}".format(name.upper(), version)))
                assert result.success
                snapshot = manager.read_credential(name)
                assert snapshot.is_valid()
                assert snapshot.module_name == name
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(rotator, name) for name in names]
        for future in futures:
            future.result(timeout=30)

    assert errors == [], errors
    for index, name in enumerate(names, start=1):
        current = manager.get_credential(name, requester=SYSTEM_PRINCIPAL)
        assert current.access_key_id == "AKIA_{}_{:03d}".format(name.upper(), iterations)
        assert current.version == iterations + 1  # baseline seed is v1, each rotate bumps
        # Rotation history is per-module and never contains another module's keys.
        history_keys = {item.access_key_id for item in manager.history(name)}
        assert all(name.upper() in key for key in history_keys)


# ---------------------------------------------------------------------------
# Access control: cross-module reads must fail
# ---------------------------------------------------------------------------


def test_cross_module_credential_read_raises():
    manager = ModuleCredentialManager()
    manager.register(MODULE_A, make_snapshot(MODULE_A, "AKIA_SECRET_A"))
    manager.register(MODULE_B, make_snapshot(MODULE_B, "AKIA_SECRET_B"))
    manager.register(MODULE_C, make_snapshot(MODULE_C, "AKIA_SECRET_C"))

    # Explicit requester that is a different module is denied.
    with pytest.raises(CredentialAccessDeniedError):
        manager.read_credential(MODULE_A, requester=MODULE_B)
    with pytest.raises(PermissionError):
        manager.get_credential(MODULE_C, requester=MODULE_A)

    # Inside B's scope, attempting to read A's slot is denied even though the
    # scope itself is valid.
    with manager.scope(MODULE_B):
        assert manager.current_credential().access_key_id == "AKIA_SECRET_B"
        with pytest.raises(CredentialAccessDeniedError):
            manager.read_credential(MODULE_A)

    # The owning module and the trusted core principal are allowed.
    with manager.scope(MODULE_A):
        assert manager.current_credential().access_key_id == "AKIA_SECRET_A"
    assert manager.get_credential(MODULE_A, requester=SYSTEM_PRINCIPAL).access_key_id == "AKIA_SECRET_A"


def test_read_without_context_or_name_raises():
    manager = ModuleCredentialManager()
    with pytest.raises(Exception):
        manager.read_credential()


# ---------------------------------------------------------------------------
# Rotation failure fallback
# ---------------------------------------------------------------------------


def test_failed_rotation_retains_last_known_good_credentials():
    manager = ModuleCredentialManager()
    manager.register("rotating_module", make_snapshot("rotating_module", "AKIA_LAST_GOOD"))

    def broken_provider(module_name):
        raise RuntimeError("STS endpoint unreachable")

    result = manager.rotate("rotating_module", provider=broken_provider)
    assert isinstance(result, RotationResult)
    assert result.success is False
    assert result.current.access_key_id == "AKIA_LAST_GOOD"
    assert result.previous.access_key_id == "AKIA_LAST_GOOD"
    assert "STS endpoint unreachable" in result.error

    # The module can still build boto credentials from the retained snapshot.
    assert manager.read_credential("rotating_module").to_boto_session_kwargs()["aws_access_key_id"] == "AKIA_LAST_GOOD"
    assert manager.last_errors["rotating_module"]

    # Invalid candidate values are rejected and do not replace good creds.
    invalid = manager.rotate("rotating_module", {"AccessKeyId": "", "SecretAccessKey": ""})
    assert invalid.success is False
    assert manager.read_credential("rotating_module").access_key_id == "AKIA_LAST_GOOD"

    # A validator rejecting the candidate behaves the same way.
    def reject_validator(snapshot):
        raise ValueError("credential failed validation")

    rejected = manager.rotate(
        "rotating_module",
        {"AccessKeyId": "AKIA_BAD_CANDIDATE", "SecretAccessKey": "bad"},
        validator=reject_validator,
    )
    assert rejected.success is False
    assert manager.read_credential("rotating_module").access_key_id == "AKIA_LAST_GOOD"

    # Strict callers can opt into an exception.
    with pytest.raises(CredentialRotationError):
        manager.rotate_or_raise("rotating_module", provider=broken_provider)


def test_failed_primary_uses_fallback_provider():
    manager = ModuleCredentialManager()
    manager.register("fallback_module", make_snapshot("fallback_module", "AKIA_ORIGINAL"))
    manager.register(MODULE_B, make_snapshot(MODULE_B, "AKIA_OTHER_MODULE"))

    def broken_provider(module_name):
        raise ConnectionError("rotation service down")

    def fallback_provider(module_name):
        return {
            "AccessKeyId": "AKIA_FALLBACK_CRED",
            "SecretAccessKey": "fallback-secret",
            "SessionToken": "fallback-token",
        }

    result = manager.rotate(
        "fallback_module",
        provider=broken_provider,
        fallback_provider=fallback_provider,
    )
    assert result.success is True
    assert result.used_fallback is True
    assert result.current.access_key_id == "AKIA_FALLBACK_CRED"
    assert result.current.source == "fallback"
    assert result.current.session_token == "fallback-token"
    assert result.previous.access_key_id == "AKIA_ORIGINAL"
    assert manager.history("fallback_module")[0].access_key_id == "AKIA_ORIGINAL"

    # The fallback rotation must not touch the unrelated module.
    assert manager.read_credential(MODULE_B).access_key_id == "AKIA_OTHER_MODULE"


def test_successful_rotation_isolates_target_and_records_history():
    manager = ModuleCredentialManager(baseline=BASELINE)
    manager.ensure(MODULE_A)
    manager.ensure(MODULE_B)

    result = manager.rotate(MODULE_A, make_snapshot(MODULE_A, "AKIA_A_NEW"))
    assert result.success
    assert result.current.version == 2
    assert result.previous.access_key_id == BASELINE.access_key_id
    assert manager.history(MODULE_A)[-1].access_key_id == BASELINE.access_key_id

    assert manager.read_credential(MODULE_A).access_key_id == "AKIA_A_NEW"
    assert manager.read_credential(MODULE_B).access_key_id == BASELINE.access_key_id

    status = manager.status()
    assert status[MODULE_A]["valid"] is True
    assert status[MODULE_A]["access_key_id"] == "AKIA_A_NEW"
    assert "secret" not in str(status[MODULE_A]["secret_access_key"]).lower() or "*" in status[MODULE_A]["secret_access_key"]


# ---------------------------------------------------------------------------
# Main integration with the existing module interface
# ---------------------------------------------------------------------------


class _FakeBotoSession:
    """Records the credential kwargs Pacu builds a boto session with."""

    instances = []

    def __init__(self, region_name=None, **kwargs):
        self.region_name = region_name
        self.init_kwargs = kwargs
        self.client_calls = []
        type(self).instances.append(self)

    def client(self, service, config=None):
        client = MagicMock(name="fake-boto-client-{}".format(service))
        client._pacu_session_kwargs = self.init_kwargs
        self.client_calls.append((service, config))
        return client

    def resource(self, service, region_name=None, config=None):
        return MagicMock(name="fake-boto-resource-{}".format(service))


@pytest.fixture
def fake_boto_session(monkeypatch):
    _FakeBotoSession.instances = []
    import boto3.session as boto3_session_module

    monkeypatch.setattr(boto3_session_module, "Session", _FakeBotoSession)
    # Avoid touching the shared SQLAlchemy session from worker threads; the
    # user-agent config is irrelevant to credential resolution under test.
    from pacu.main import Main

    monkeypatch.setattr(Main, "get_botocore_conf", lambda self, region=None, user_agent=None, parameter_validation=True: MagicMock())
    yield _FakeBotoSession


def test_main_concurrent_modules_use_isolated_credentials_and_rotation(pacu, fake_boto_session):
    """End-to-end through Main.get_boto3_client with 3 concurrent modules."""
    manager = pacu.get_credential_manager()
    assert manager.get_baseline() is not None

    keys = {
        MODULE_A: "AKIA_MAIN_A",
        MODULE_B: "AKIA_MAIN_B",
        MODULE_C: "AKIA_MAIN_C",
    }
    for name, key in keys.items():
        pacu.register_module_credentials(name, access_key_id=key, secret_access_key="secret-" + name)

    def run_module(name):
        with pacu.module_credential_scope(name):
            session = pacu.get_boto_session()
            client = pacu.get_boto3_client("s3", "us-east-1")
            info = pacu.key_info()
            return {
                "module": name,
                "session_key": session.init_kwargs["aws_access_key_id"],
                "client_key": client._pacu_session_kwargs["aws_access_key_id"],
                "key_info_key": info["AccessKeyId"],
                "key_info_module": info["ModuleName"],
            }

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(run_module, (MODULE_A, MODULE_B, MODULE_C)))

    by_module = {row["module"]: row for row in results}
    for name, key in keys.items():
        assert by_module[name]["session_key"] == key
        assert by_module[name]["client_key"] == key
        assert by_module[name]["key_info_key"] == key
        assert by_module[name]["key_info_module"] == name

    # Rotate only module A through the public Main API.
    rotation = pacu.rotate_module_credentials(MODULE_A, {
        "AccessKeyId": "AKIA_MAIN_A_ROTATED",
        "SecretAccessKey": "secret-A-rotated",
    })
    assert rotation.success

    with ThreadPoolExecutor(max_workers=3) as pool:
        after = list(pool.map(run_module, (MODULE_A, MODULE_B, MODULE_C)))

    after_by_module = {row["module"]: row for row in after}
    assert after_by_module[MODULE_A]["session_key"] == "AKIA_MAIN_A_ROTATED"
    assert after_by_module[MODULE_A]["key_info_key"] == "AKIA_MAIN_A_ROTATED"
    assert after_by_module[MODULE_B]["session_key"] == "AKIA_MAIN_B"
    assert after_by_module[MODULE_C]["session_key"] == "AKIA_MAIN_C"

    # Cross-module reads through Main's API are denied.
    with pytest.raises((CredentialAccessDeniedError, PermissionError)):
        pacu.get_module_credentials(MODULE_A, requester=MODULE_B)

    # Every boto session constructed by the fake factory carried only the
    # credential of the scope it ran in.
    used_keys = {instance.init_kwargs.get("aws_access_key_id") for instance in fake_boto_session.instances}
    assert used_keys <= set(keys.values()) | {"AKIA_MAIN_A_ROTATED", "testing"}


def test_main_legacy_interface_still_uses_shared_session(pacu):
    """Without a module scope, the original shared-session path is unchanged."""
    # The conftest pacu fixture called set_keys("pytest", "testing", ...).
    info = pacu.key_info()
    assert info["AccessKeyId"] == "testing"

    session = pacu.get_boto_session()
    assert session.get_credentials().access_key == "testing"
    assert session.get_credentials().secret_key == "testing"


def test_main_failed_rotation_fallback_via_api(pacu):
    pacu.register_module_credentials("api_module", access_key_id="AKIA_API_GOOD", secret_access_key="api-secret")

    def broken(provider_name):
        raise RuntimeError("rotate endpoint 500")

    result = pacu.rotate_module_credentials("api_module", provider=broken)
    assert result.success is False
    assert pacu.get_module_credentials("api_module", requester=SYSTEM_PRINCIPAL).access_key_id == "AKIA_API_GOOD"

    fallback = pacu.rotate_module_credentials(
        "api_module",
        provider=broken,
        fallback_provider=lambda name: {"AccessKeyId": "AKIA_API_FALLBACK", "SecretAccessKey": "fb"},
    )
    assert fallback.success and fallback.used_fallback
    assert pacu.get_module_credentials("api_module", requester=SYSTEM_PRINCIPAL).access_key_id == "AKIA_API_FALLBACK"


def test_module_credentials_are_persisted_to_database(pacu, db):
    """Explicit assignments/rotations mirror to the module_credential table."""
    pacu.register_module_credentials(
        "persist_module",
        access_key_id="AKIA_PERSIST_1",
        secret_access_key="persist-secret-1",
        session_token="persist-token",
    )
    row = db.query(ModuleCredential).filter_by(module_name="persist_module").one()
    assert row.access_key_id == "AKIA_PERSIST_1"
    assert row.secret_access_key == "persist-secret-1"
    assert row.credential_version == 1

    pacu.rotate_module_credentials("persist_module", {
        "AccessKeyId": "AKIA_PERSIST_2",
        "SecretAccessKey": "persist-secret-2",
    })
    db.expire_all()
    row = db.query(ModuleCredential).filter_by(module_name="persist_module").one()
    assert row.access_key_id == "AKIA_PERSIST_2"
    assert row.credential_version == 2

    # A fresh manager loads the persisted slot.
    fresh_manager = ModuleCredentialManager()
    active_session = pacu.get_active_session()
    pacu._load_module_credentials(fresh_manager, active_session)
    loaded = fresh_manager.get_credential("persist_module", requester=SYSTEM_PRINCIPAL)
    assert loaded is not None
    assert loaded.access_key_id == "AKIA_PERSIST_2"


def test_exec_module_runs_inside_credential_scope(pacu, monkeypatch):
    """The real exec_module path scopes module.main automatically."""
    import pacu.main as pacu_main_module

    captured = {}

    class FakeModule:
        module_info = {"name": "fake_isolated_module", "category": "test"}

        class parser:
            @staticmethod
            def parse_args(argv):
                return MagicMock(regions=None)

        @staticmethod
        def main(args, pacu_main):
            captured["scope"] = pacu_main.get_credential_manager().current_module
            captured["info"] = pacu_main.key_info()
            return {"ok": True}

        @staticmethod
        def summary(data, pacu_main):
            return "fake module summary"

    monkeypatch.setattr(pacu_main_module, "import_module_by_name", lambda name, include=None: FakeModule)
    pacu.register_module_credentials(
        "fake_isolated_module", access_key_id="AKIA_FAKE_MODULE", secret_access_key="fake-secret"
    )

    pacu.exec_module(["run", "fake_isolated_module"])

    assert captured["scope"] == "fake_isolated_module"
    assert captured["info"]["AccessKeyId"] == "AKIA_FAKE_MODULE"


def test_three_real_exec_module_runs_concurrent_rotation_isolation(pacu, monkeypatch):
    """Three modules launched through exec_module in threads: rotate one only."""
    import pacu.main as pacu_main_module

    names = ("concurrent_mod_a", "concurrent_mod_b", "concurrent_mod_c")
    keys = {name: "AKIA_CONCURRENT_" + name[-1].upper() for name in names}
    for name in names:
        pacu.register_module_credentials(name, access_key_id=keys[name], secret_access_key="secret-" + name)

    # Keep the concurrent worker threads away from the shared SQLAlchemy Session
    # and the console/file logger; credential resolution is what is under test.
    stub_session = SimpleNamespace(
        name="test", access_key_id="testing", secret_access_key="testing",
        session_token="testing", session_regions=["all"], key_alias="pytest",
    )
    monkeypatch.setattr(pacu, "get_active_session", lambda: stub_session)
    monkeypatch.setattr(pacu, "print", lambda *args, **kwargs: True)

    ready_lock = threading.Lock()
    ready_count = {"n": 0}
    all_ready = threading.Event()
    proceed = threading.Event()
    captured = {}
    capture_lock = threading.Lock()

    def make_fake_module(name):
        class FakeConcurrentModule:
            module_info = {"name": name, "category": "test"}

            class parser:
                @staticmethod
                def parse_args(argv):
                    return MagicMock(regions=None)

            @staticmethod
            def main(args, pacu_main):
                with ready_lock:
                    ready_count["n"] += 1
                    if ready_count["n"] == 3:
                        all_ready.set()
                assert all_ready.wait(timeout=10)
                before = pacu_main.key_info()["AccessKeyId"]
                assert proceed.wait(timeout=10)
                after = pacu_main.key_info()["AccessKeyId"]
                scope = pacu_main.get_credential_manager().current_module
                with capture_lock:
                    captured[name] = {"before": before, "after": after, "scope": scope}
                return {"module": name}

            @staticmethod
            def summary(data, pacu_main):
                return "summary for " + name

        return FakeConcurrentModule

    modules_by_name = {name: make_fake_module(name) for name in names}
    monkeypatch.setattr(
        pacu_main_module,
        "import_module_by_name",
        lambda module_name, include=None: modules_by_name[module_name.lower()],
    )

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(pacu.exec_module, ["run", name]) for name in names]
        assert all_ready.wait(timeout=10)
        # Give the workers a moment to block inside their main() on `proceed`.
        time.sleep(0.2)

        rotation = pacu.rotate_module_credentials(
            "concurrent_mod_a", {"AccessKeyId": "AKIA_CONCURRENT_A_ROTATED", "SecretAccessKey": "rot"}
        )
        assert rotation.success
        proceed.set()

        for future in futures:
            future.result(timeout=30)

    assert set(captured.keys()) == set(names)
    for name in names:
        assert captured[name]["scope"] == name
        assert captured[name]["before"] == keys[name]

    assert captured["concurrent_mod_a"]["after"] == "AKIA_CONCURRENT_A_ROTATED"
    assert captured["concurrent_mod_b"]["after"] == keys["concurrent_mod_b"]
    assert captured["concurrent_mod_c"]["after"] == keys["concurrent_mod_c"]

    # The manager state and the persisted row agree for the rotated module only.
    assert pacu.get_module_credentials("concurrent_mod_a", requester=SYSTEM_PRINCIPAL).access_key_id == "AKIA_CONCURRENT_A_ROTATED"
    assert pacu.get_module_credentials("concurrent_mod_b", requester=SYSTEM_PRINCIPAL).access_key_id == keys["concurrent_mod_b"]
