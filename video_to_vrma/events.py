"""Bounded capture event history; notify asyncio subscribers from the capture thread."""
import asyncio
import json
import threading
from collections import deque

from anyio import CancelScope
from fastapi.responses import StreamingResponse

TERMINAL = frozenset(("finished", "failed"))


class _Subscriber:
    def __init__(self, log, loop):
        self.log = log
        self.loop = loop
        self.wake = asyncio.Event()
        self.pending = False

    def notify_locked(self):
        if not self.pending:
            self.pending = True
            self.loop.call_soon_threadsafe(self._notify)

    def _notify(self):
        with self.log.cv:
            self.pending = False
        self.wake.set()


class EventLog:
    def __init__(self):
        self.cv = threading.Condition()
        self.events = deque(maxlen=12)
        self.event_seq = 0
        self._subscribers = set()

    def _append_locked(self, kind, **data):
        self.event_seq += 1
        self.events.append((self.event_seq, dict(type=kind, **data)))

    def _notify_locked(self):
        self.cv.notify_all()
        for subscriber in tuple(self._subscribers):
            try:
                subscriber.notify_locked()
            except RuntimeError:  # event loop already closed
                self._subscribers.discard(subscriber)

    def emit(self, kind, **data):
        with self.cv:
            self._append_locked(kind, **data)
            self._notify_locked()

    def finish(self, error=None):
        """Publish terminal events and status atomically, after resource cleanup."""
        with self.cv:
            self.error = error
            if error is None:
                self.state = 'finished'
                self._append_locked('final', frames=self.frames, recorded=self.final is not None)
                self._append_locked('done')
            else:
                self.state = 'failed'
                self._append_locked('error', message=error)
            self._notify_locked()


async def events(job, keepalive=5):
    seq = 0
    subscriber = _Subscriber(job, asyncio.get_running_loop())
    wake = subscriber.wake
    with job.cv:
        job._subscribers.add(subscriber)
    try:
        while True:
            # Clear while holding the same lock used by emit: no lost wakeups.
            with job.cv:
                wake.clear()
                batch = [(n, e) for n, e in job.events if n > seq]
                terminal = job.state in TERMINAL
            if not batch:
                if terminal:
                    return
                try:
                    await asyncio.wait_for(wake.wait(), keepalive)
                except asyncio.TimeoutError:
                    yield ': keepalive\n\n'
                continue
            if batch[0][0] > seq + 1:
                yield 'data: ' + json.dumps({'type': 'gap', 'missed': batch[0][0] - seq - 1}) + '\n\n'
            for n, event in batch:
                seq = n
                yield 'data: ' + json.dumps(event, separators=(',', ':')) + '\n\n'
                if event['type'] == 'done':
                    yield 'data: [DONE]\n\n'
                    return
                if event['type'] == 'error':
                    return
    finally:
        with job.cv:
            job._subscribers.discard(subscriber)


class CaptureEventStream(StreamingResponse):
    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with CancelScope(shield=True):
                await self.body_iterator.aclose()
