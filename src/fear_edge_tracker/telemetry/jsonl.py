"""Bounded diagnostic writer."""
import json
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from time import monotonic
from uuid import uuid4

from .. import parameters as params


class EdgeLog:
    def __init__(self, path):
        self._stream = open(path, "x", encoding="utf-8")
        self._queue = Queue(params.LOG_QUEUE_CAPACITY)
        self._stop = Event()
        self._lock = Lock()
        self._sequence = self._dropped = 0
        self._start = monotonic()
        self._run = uuid4().hex
        self.last_error = None
        self._writer = Thread(target=self._write, daemon=True)
        self._writer.start()

    def emit(self, event, **fields):
        with self._lock:
            if self._stop.is_set():
                return
            record = dict(schema_version=1, run_id=self._run, sequence=self._sequence,
                          elapsed_ms=(monotonic()-self._start)*1000, event=event, **fields)
            self._sequence += 1
            if self._dropped:
                record["dropped_records"] = self._dropped
            try:
                self._queue.put_nowait(record)
            except Full:
                self._dropped += 1
            else:
                self._dropped = 0

    def _write(self):
        try:
            with self._stream:
                while not self._stop.is_set() or not self._queue.empty():
                    try:
                        record = self._queue.get(timeout=params.LOG_POLL_SECONDS)
                    except Empty:
                        continue
                    self._stream.write(json.dumps(record, allow_nan=False)+"\n")
        except (OSError, ValueError, TypeError) as error:
            self.last_error = str(error)

    def close(self):
        with self._lock:
            self._stop.set()
        self._writer.join()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
