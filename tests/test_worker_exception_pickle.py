"""Regression: a non-picklable provider exception must not break the run ProcessPool.

litellm errors like ``BadRequestError`` take required positional args in ``__init__``
(``model``, ``llm_provider``), so they cannot be reconstructed by the pickle machinery
that the ``ProcessPoolExecutor`` uses to ship a worker exception back to the parent.
When such an exception is chained (``raise RuntimeError(...) from exc``) the parent's
``recv()`` fails to unpickle the ``__cause__`` and the whole pool dies with
``BrokenProcessPool`` -- taking every other in-flight task with it.

The fix (single.py / baseline.py) re-raises a clean ``RuntimeError`` with ``from None``
at the worker boundary, so only a picklable error crosses the pool and the failure is
isolated to its own task.
"""

from concurrent.futures import ProcessPoolExecutor


class UnpicklableProviderError(Exception):
    """Mirrors litellm.BadRequestError: __init__ needs positional args, so a bare
    pickle.loads of an instance raises TypeError (cannot be reconstructed)."""

    def __init__(self, message, model, llm_provider):
        super().__init__(message)
        self.model = model
        self.llm_provider = llm_provider


def _worker_from_none():
    try:
        raise UnpicklableProviderError("bad request", model="m", llm_provider="p")
    except Exception as exc:
        # The fix: drop the cause chain so nothing unpicklable crosses the pool.
        raise RuntimeError(f"failed: {type(exc).__name__}: {exc}") from None


def test_from_none_keeps_pool_alive_and_failure_isolated():
    """The worker error returns as a clean RuntimeError and the pool stays usable."""
    with ProcessPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_worker_from_none)
        try:
            fut.result()
        except RuntimeError as exc:
            assert "UnpicklableProviderError" in str(exc)
            assert "bad request" in str(exc)
        else:
            raise AssertionError("expected the RuntimeError to propagate")

        # The pool is still alive: a second task completes normally.
        assert pool.submit(int, "7").result() == 7
