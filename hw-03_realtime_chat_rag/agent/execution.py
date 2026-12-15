from contextvars import ContextVar
from threading import Event
from time import monotonic


class ExecutionStopped(Exception):
    def __init__(self, status):
        super().__init__(status)
        self.status = status


class Execution:
    def __init__(self, seconds, emit):
        self.deadline = monotonic() + seconds
        self.cancelled = Event()
        self.emit = emit

    def remaining(self):
        if self.cancelled.is_set():
            raise ExecutionStopped("cancelled")
        remaining = self.deadline - monotonic()
        if remaining <= 0:
            raise ExecutionStopped("timed_out")
        return remaining


active = ContextVar("active_execution", default=None)


def io_timeout(seconds):
    execution = active.get()
    return min(seconds, execution.remaining()) if execution else seconds
