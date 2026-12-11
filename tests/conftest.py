# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Michael Holm
# Developed at Purdue University

"""Session-wide guards for the test suite."""

import os

import pytest


class ProcessExitCalled(BaseException):
    """Raised in place of os._exit during a test.

    It derives from BaseException so an ``except Exception`` in the code under
    test cannot swallow it.
    """


@pytest.fixture(autouse=True)
def forbid_process_exit(monkeypatch):
    """Make os._exit fail the test instead of ending the process.

    The application calls os._exit(0) when the training monitor is closed with
    the X.  During a test that would end pytest at once with exit status 0, so
    CI would pass with the remaining tests never run.  sys.exit needs no guard:
    it raises SystemExit, which pytest reports as a failure of that test.

    A test that means to trigger os._exit patches it itself, which replaces
    this stand-in for that test.
    """
    calls = []

    def refuse(code=0):
        calls.append(code)
        raise ProcessExitCalled(
            f"os._exit({code}) was called; outside the tests it ends the process"
        )

    monkeypatch.setattr(os, "_exit", refuse)
    yield
    if calls:
        pytest.fail(
            f"os._exit was called {len(calls)} time(s) during the test", pytrace=False
        )
