"""Thread-safe publish/subscribe bus: the only channel from core objects to the outside world."""
import fnmatch
import logging
import threading

log = logging.getLogger("mosaic")


class Bus:
    """`subscribe(pattern, fn)`: fn(topic, **data) is called for every emitted topic matching the
    glob pattern ("camera.*", "*"), on the emitting thread. Exceptions in subscribers are logged
    and never reach the emitter."""

    def __init__(self):
        self._subs = []
        self._lock = threading.Lock()

    def subscribe(self, pattern, fn):
        with self._lock:
            self._subs.append((pattern, fn))
        return lambda: self.unsubscribe(pattern, fn)

    def unsubscribe(self, pattern, fn):
        with self._lock:
            try:
                self._subs.remove((pattern, fn))
            except ValueError:
                pass

    def emit(self, topic, **data):
        with self._lock:
            subs = [fn for pattern, fn in self._subs if fnmatch.fnmatchcase(topic, pattern)]
        for fn in subs:
            try:
                fn(topic, **data)
            except Exception:
                log.exception("event subscriber failed on %s", topic)

    def log(self, message, level="info"):
        getattr(log, level if level in ("info", "warning", "error") else "info")(message)
        self.emit("log", level=level, message=message)
