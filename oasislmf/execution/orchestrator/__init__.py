"""The event-worker orchestrator: runs the kernel's stages in-process, one event at a time, on a pool of workers."""

WORKER_MODULE = 'oasislmf.execution.orchestrator.worker'
"""The module a pool worker runs (``python -m``); the resource monitor recognises workers by it."""
