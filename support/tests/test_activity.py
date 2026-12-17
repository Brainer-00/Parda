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
    from support.web.tasks import TaskCoordinator
    slot = TaskCoordinator()
    token = slot.claim("Video")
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
    replacement = slot.claim("Images",token.id)
    slot.finish(token)
    replacement.wait()
    assert slot.cancel() and replacement.cancelled
    slot.finish(replacement)

def test_task_confirmation_and_replacement_waits_for_cleanup():
    from threading import Event, Thread
    from support.web.tasks import TaskCoordinator, BusyTask
    gate = TaskCoordinator()
    video = gate.claim("Video")
    video.stage = "Frame 5 of 10"
    with pytest.raises(BusyTask,match="Video.*Frame 5"):
        gate.claim("Images")
    assert not video.cancelled
    assert not gate.cancel("Images")
    image = gate.claim("Images",video.id)
    assert video.cancelled
    assert gate.snapshot()["section"] == "Images"
    with pytest.raises(BusyTask,match="Images"):
        gate.claim("Presenter",video.id)
    waiting = Event()
    t = Thread(target=lambda: (image.wait(), waiting.set()))
    t.start()
    assert not waiting.wait(.05)
    gate.finish(video)
    assert waiting.wait(1)
    t.join()
    assert gate.owns(image)
    gate.finish(image)
    assert gate.snapshot() is None


def test_declined_replacement_does_not_cancel_active_task():
    from parda.cancellation import ProcessingCancelled
    from support.web.tasks import TaskCoordinator
    gate = TaskCoordinator()
    first = gate.claim("Video")
    with pytest.raises(ProcessingCancelled):
        gate.claim("Images", "declined")
    assert gate.owns(first)
    gate.finish(first)


def test_chained_replacements_wait_for_original_worker():
    from threading import Event, Thread
    from support.web.tasks import TaskCoordinator
    gate = TaskCoordinator()
    first = gate.claim("Video")
    second = gate.claim("Images", first.id)
    third = gate.claim("Presenter", second.id)
    ended = Event()
    worker = Thread(target=lambda: (gate.finish(second), ended.set()))
    worker.start()
    assert not ended.wait(.05)
    gate.finish(first)
    assert ended.wait(1)
    worker.join()
    third.wait()
    assert gate.owns(third)
    gate.finish(third)
    assert gate.snapshot() is None
