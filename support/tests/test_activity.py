import pytest
from support.web.activity import activity_text, stream_job


def test_activity_escapes_text_and_reports_actual_fraction():
    html = activity_text("<stage>", "Frame 3 of 4", .75)
    assert "&lt;stage&gt;" in html and "Frame 3 of 4" in html
    assert 'aria-valuenow="75"' in html and "75%" in html
    assert "is-indeterminate" in activity_text("Loading")


def test_stream_preserves_event_order_and_result():
    def job(emit):
        emit("Detecting")
        emit("Masking", "Frame 1 of 2", .5)
        return 42
    assert list(stream_job(job)) == [
        ("progress", ("Detecting", "", None)),
        ("progress", ("Masking", "Frame 1 of 2", .5)),
        ("result", 42)]


def test_stream_propagates_failure():
    def job(emit):
        emit("Detecting")
        raise ValueError("test")
    stream = stream_job(job)
    assert next(stream)[0] == "progress"
    with pytest.raises(ValueError):
        next(stream)


def test_cancellation_stops_stream_and_worker():
    from threading import Event
    from parda.cancellation import ProcessingCancelled
    from support.web.activity import JobSlot
    slot = JobSlot()
    token = slot.begin()
    exited = Event()
    def job(emit):
        try:
            emit("Working")
            token._event.wait(2)
            token.check()
        finally:
            exited.set()
    stream = stream_job(job,token)
    assert next(stream)[0] == "progress"
    assert slot.cancel()
    with pytest.raises(ProcessingCancelled):
        next(stream)
    assert exited.is_set()
    replacement = slot.begin()
    slot.finish(token)
    assert slot.cancel() and replacement.cancelled
