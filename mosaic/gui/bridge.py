"""Core events -> Qt signals, and running blocking core calls off the GUI thread."""
from PyQt6 import QtCore


class QtBridge(QtCore.QObject):
    """Re-emits every core event as `event(topic, data)` on the GUI thread (queued)."""
    event = QtCore.pyqtSignal(str, object)

    def __init__(self, bus, parent=None):
        super().__init__(parent)
        self._unsub = bus.subscribe("*", self._forward)

    def _forward(self, topic, **data):
        self.event.emit(topic, data)   # thread-safe: Qt queues it to the bridge's thread

    def close(self):
        self._unsub()


class _Signals(QtCore.QObject):
    done = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(object)


class _Task(QtCore.QRunnable):
    def __init__(self, fn, args, kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self.signals = _Signals()

    def run(self):
        try:
            result = self.fn(*self.args, **self.kwargs)
        except BaseException as e:   # noqa: BLE001 - reported to the GUI
            self.signals.failed.emit(e)
        else:
            self.signals.done.emit(result)


_alive = set()   # keep signal objects alive until delivered


def run_async(fn, *args, on_done=None, on_error=None, **kwargs):
    """Run fn(*args, **kwargs) on the global thread pool; callbacks run on the GUI thread."""
    task = _Task(fn, args, kwargs)
    sig = task.signals
    _alive.add(sig)

    def finish(cb, value):
        _alive.discard(sig)
        if cb is not None:
            cb(value)

    sig.done.connect(lambda r: finish(on_done, r))
    sig.failed.connect(lambda e: finish(on_error, e))
    QtCore.QThreadPool.globalInstance().start(task)
    return task
