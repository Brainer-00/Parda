"""Cooperative cancellation for bounded media processing."""
from threading import Event


class ProcessingCancelled(Exception):
    """The operator cancelled the current media job."""


class Cancellation:
    def __init__(self):
        self._event = Event()

    def cancel(self):
        self._event.set()

    @property
    def cancelled(self):
        return self._event.is_set()

    def check(self):
        if self.cancelled:
            raise ProcessingCancelled("Processing cancelled")
