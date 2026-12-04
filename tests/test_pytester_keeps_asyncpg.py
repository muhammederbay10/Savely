"""In-process pytest runs (`pytester`) never unload asyncpg (SAV-72).

After an in-process run, pytester puts back the `sys.modules` it saved before
the run, so a module first imported during the run is dropped and imported
afresh by the next test that needs it. asyncpg's compiled modules can't be
imported twice in one process: the second copy crashes Python (SIGSEGV in
`BaseProtocol.__init__`) on its next connection, and the whole test run dies.
The live gate tests run such sessions, and they import asyncpg when they reach
a database fixture. `tests/conftest.py` imports asyncpg before any test, so
every saved `sys.modules` already holds it and nothing is dropped.
"""

import sys
from types import ModuleType

import pytest

ASYNCPG_COMPILED_MODULES = (
    "asyncpg.pgproto.pgproto",
    "asyncpg.protocol.protocol",
    "asyncpg.protocol.record",
)
TEST_THAT_IMPORTS_ASYNCPG = """
import asyncpg


def test_imports_asyncpg():
    assert asyncpg.connect
"""


def loaded_asyncpg_modules() -> dict[str, ModuleType | None]:
    return {name: sys.modules.get(name) for name in ASYNCPG_COMPILED_MODULES}


# Read when this file is collected, before any test (and so any pytester run) starts.
ASYNCPG_AT_COLLECTION = loaded_asyncpg_modules()


def test_asyncpg_is_loaded_before_tests_and_kept_by_in_process_runs(
    pytester: pytest.Pytester,
) -> None:
    pytester.makepyfile(TEST_THAT_IMPORTS_ASYNCPG)

    result = pytester.runpytest_inprocess(
        "-p", "no:cacheprovider", "-o", "asyncio_default_fixture_loop_scope=function"
    )

    result.assert_outcomes(passed=1)
    missing = [name for name, module in ASYNCPG_AT_COLLECTION.items() if module is None]
    assert missing == []
    # The same module objects, not copies imported again after the run.
    assert loaded_asyncpg_modules() == ASYNCPG_AT_COLLECTION
