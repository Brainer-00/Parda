"""Request-scoped progress streaming and branded, content-free activity UI."""
from concurrent.futures import ThreadPoolExecutor
from html import escape
from queue import Empty, Queue
from threading import Lock

from parda.cancellation import Cancellation

EMBLEM = """<div class="parda-loading-mark" aria-hidden="true">
<svg viewBox="0 0 100 100" fill="none">
<circle class="parda-orbit" cx="50" cy="50" r="45" stroke="currentColor" stroke-width="1.5" stroke-dasharray="65 218" stroke-linecap="round"/>
<g stroke="currentColor" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"><path d="M20 35V24Q20 20 24 20H35M65 20H76Q80 20 80 24V35M80 65V76Q80 80 76 80H65M35 80H24Q20 80 20 76V65"/></g>
<path fill="currentColor" d="M27 46Q50 25 73 46H57A8 8 0 0 0 43 46ZM27 54H43A8 8 0 0 0 57 54H73Q50 75 27 54Z"/>
<path class="parda-scan" d="M24 50H76" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-dasharray="3 5"/>
</svg></div>"""


def activity_text(stage, detail="", fraction=None):
    label = escape(str(stage))
    note = escape(str(detail))
    if fraction is None:
        bar = '<div class="parda-progress is-indeterminate"><i></i></div>'
        percent = ""
    else:
        value = max(0., min(1., float(fraction)))
        bar = (f'<div class="parda-progress" role="progressbar" aria-label="Frames processed" '
               f'aria-valuemin="0" aria-valuemax="100" aria-valuenow="{value*100:.0f}">'
               f'<i style="transform:scaleX({value:.6f})"></i></div>')
        percent = f'<span class="parda-percent">{value*100:.0f}%</span>'
    return (f'<div class="parda-activity-copy"><div class="parda-activity-title">'
            f'<strong>{label}</strong>{percent}</div>'
            f'<p role="status">{note}</p>{bar}</div>')


class JobSlot:
    """One local operator: cancel the old job before accepting a new one."""
    def __init__(self):
        self._lock = Lock()
        self._current = None

    def begin(self):
        with self._lock:
            if self._current is not None:
                self._current.cancel()
            self._current = Cancellation()
            return self._current

    def cancel(self):
        with self._lock:
            if self._current is not None:
                self._current.cancel()
                self._current = None
                return True
            return False

    def finish(self, token):
        with self._lock:
            if self._current is token:
                self._current = None


def stream_job(job, token=None):
    """Stream progress; closing the generator also signals the media worker."""
    token = token or Cancellation()
    events = Queue()

    def emit(stage, detail="", fraction=None):
        token.check()
        events.put((stage, detail, fraction))

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="parda-job") as pool:
        future = pool.submit(job, emit)
        try:
            while True:
                token.check()
                try:
                    event = events.get(timeout=.1)
                except Empty:
                    if future.done():
                        break
                else:
                    token.check()
                    yield "progress", event
            token.check()
            yield "result", future.result()
        finally:
            if not future.done():
                token.cancel()
