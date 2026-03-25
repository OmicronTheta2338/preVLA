"""Single-owner control loop. Only policy computation runs on the worker."""
from concurrent.futures import ThreadPoolExecutor

from .config import horizon


class ActionBuffer:
    def __init__(self):
        self.actions = {}
        self.last_tick = -1
        self.last_source = -1

    def publish(self, source, first_tick, chunk, now):
        if first_tick < source or now < source:
            raise ValueError("invalid chunk chronology")
        if source <= self.last_source:
            return
        entries = {first_tick + i: action for i, action in enumerate(chunk)
                   if first_tick + i >= now and first_tick + i > self.last_tick}
        if not entries:
            return
        # Preserve only the bridge before the replacement plan begins.
        first_usable = min(entries)
        self.actions = {t: a for t, a in self.actions.items() if now <= t < first_usable}
        self.actions.update(entries)
        self.last_source = source

    def pop(self, tick):
        if tick <= self.last_tick:
            raise ValueError("control ticks must increase")
        self.last_tick = tick
        self.actions = {t: a for t, a in self.actions.items() if t >= tick}
        return self.actions.pop(tick, None)


class Scheduler:
    """At most one outstanding immutable observation snapshot.

    poll before popping the current tick. delay_ms imposes a minimum release
    delay; actual inference may finish later. No queue of obsolete requests.
    """
    def __init__(self, period_ms, delay_ms):
        self.steps = horizon(delay_ms, period_ms)
        self.period_ms = period_ms
        self.buffer = ActionBuffer()
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.pending = None

    def submit(self, tick, snapshot, predict, *, anticipate):
        if self.pending is not None:
            return False
        release = tick + self.steps
        first = release if anticipate else tick
        seconds = (first - tick) * self.period_ms / 1000
        self.pending = (tick, release, first, self.worker.submit(predict, snapshot, seconds))
        return True

    def poll(self, tick):
        if self.pending is None:
            return False
        source, release, first, future = self.pending
        if tick < release or not future.done():
            return False
        self.pending = None
        self.buffer.publish(source, first, future.result(), tick)
        return True

    def close(self):
        self.worker.shutdown(wait=True, cancel_futures=True)
