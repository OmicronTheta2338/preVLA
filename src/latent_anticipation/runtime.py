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
