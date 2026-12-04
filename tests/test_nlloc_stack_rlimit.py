"""safe_subprocess_run raises the stack soft limit even when the hard one is infinite.

On Linux RLIM_INFINITY == -1, so min(32 MB, hard) used to yield -1 and the
stack (NLLoc octree SIGSEGV workaround) was never raised on HPC nodes.
"""
import resource

import pytest

import dbclust.localization as loc

TARGET = 32 * 1024 * 1024


@pytest.mark.parametrize(
    "hard, expected",
    [
        (resource.RLIM_INFINITY, (TARGET, resource.RLIM_INFINITY)),
        (64 * 1024 * 1024, (TARGET, 64 * 1024 * 1024)),
        (16 * 1024 * 1024, (16 * 1024 * 1024, 16 * 1024 * 1024)),
    ],
)
def test_stack_soft_limit_raised(monkeypatch, hard, expected):
    calls = []
    monkeypatch.setattr(loc.resource, "getrlimit", lambda _r: (8 * 1024 * 1024, hard))
    monkeypatch.setattr(loc.resource, "setrlimit", lambda _r, lim: calls.append(lim))

    out = loc.safe_subprocess_run(["true"])

    assert out.returncode == 0
    assert calls == [expected]
