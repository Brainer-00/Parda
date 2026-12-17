"""One local inference lease, independent of navigation and UI queues."""
from threading import Event, RLock
from uuid import uuid4

from parda.cancellation import Cancellation, ProcessingCancelled


class BusyTask(RuntimeError):
    pass


class Task(Cancellation):
    def __init__(self, section, previous=None):
        super().__init__()
        self.section, self.id = section, uuid4().hex
        self.previous = previous
        self.done = Event()
        self.silent = False
        self.stage = f"Waiting for {previous.section} to stop" if previous else "Preparing"

    def wait(self):
        if self.previous is not None:
            self.previous.done.wait()
            self.previous = None
        self.check()


class TaskCoordinator:
    def __init__(self):
        self._lock = RLock()
        self._current = None

    def snapshot(self):
        with self._lock:
            task = self._current
            if task is None:
                return None
            return {"section": task.section, "id": task.id,
                    "stage": task.stage, "cancelling": task.cancelled}

    def claim(self, section, approval=""):
        if approval == "declined":
            raise ProcessingCancelled()
        if approval == "unavailable":
            raise BusyTask("Could not check active task. Please retry.")
        with self._lock:
            old = self._current
            if old is not None:
                if approval != old.id:
                    raise BusyTask(f"{old.section} is active · {old.stage}. Confirm cancellation before starting {section}.")
                old.cancel()
            self._current = Task(section, old)
            return self._current

    def owns(self, token):
        with self._lock:
            return self._current is token and not token.cancelled

    def cancel(self, section=None, *, silent=False):
        with self._lock:
            token = self._current
            found = False
            while token is not None:
                if section is None or section == token.section:
                    token.silent |= silent
                    token.cancel()
                    found = True
                token = token.previous
            return found

    def finish(self, token):
        # A cancelled pending replacement cannot bypass its predecessor.
        if token.previous is not None:
            token.previous.done.wait()
        with self._lock:
            token.done.set()
            if self._current is token:
                self._current = None
