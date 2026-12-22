"""Tracking requests during the catch-up of a newly initialized session.

While the new session re-plays the buffered events after the joint window,
saved camera images of that period may be sent to the tracking matcher, one
request at a time, and the responses applied to the new session (without
inflation). The pending request at the swap is either applied after it or
discarded.
"""
from collections import OrderedDict
from threading import RLock

IMAGE_HISTORY_S = 30.


class CatchupTracking(object):
    def __init__(self, clock, record, ready, submit, done, result, apply):
        """Callables: ``clock()`` event seconds; ``record(row)``; ``ready()`` a request may be issued;
        ``submit(state, capture_s, image)`` -> pending item; ``done(item)``; ``result(item)``;
        ``apply(session, item, result)`` -> packet row."""
        self.clock, self.record, self.ready = clock, record, ready
        self.submit, self.done, self.result, self.apply = submit, done, result, apply
        self.images = OrderedDict()
        self.lock = RLock()
        self.active = False
        self.session = self.pending = self.last_success = None
        self.discard_pending = False

    def save_image(self, capture_s, image):
        with self.lock:
            self.images[capture_s] = image
            while self.images and next(iter(self.images)) < capture_s - IMAGE_HISTORY_S:
                self.images.popitem(last=False)

    def begin(self, endpoint_s, solve_start_s):
        with self.lock:
            self.active = True
            self.last_success = None
        self.record(dict(type='catchup_started', endpoint_s=endpoint_s, solve_start_s=solve_start_s))

    def attach(self, session):
        self.session = session

    def blocks_requests(self):
        with self.lock:
            if self.active:
                return True
            if self.pending is not None and self.done(self.pending):
                self.pending = None
            return self.pending is not None

    def before_frame(self, capture_s):
        with self.lock:
            if self.active and self.pending is None and self.ready():
                return self.images.get(capture_s)
        return None

    def after_frame(self, session, state, capture_s, image):
        with self.lock:
            if image is not None and self.active and self.session is session:
                self.pending = self.submit(state, capture_s, image)
                self.discard_pending = False

    def advance(self, session):
        with self.lock:
            if (not self.active or self.session is not session or self.pending is None
                    or not self.done(self.pending)):
                return
            item, self.pending = self.pending, None
            if self.discard_pending:
                self.discard_pending = False
                return
        try:
            result = self.result(item)
        except TimeoutError:
            self.record(dict(type='catchup_matcher_timeout', capture_s=item[1], apply_event_s=self.clock()))
            return
        row = self.apply(session, item, result)
        if row['decision'] == 'accepted':
            self.last_success = item[1]
        event = dict(type='catchup_response', request_index=item[0], capture_s=item[1],
                     state_capture_s=getattr(session, 'last_frame', item[1]), apply_event_s=self.clock())
        event.update(row)
        self.record(event)

    def commit(self, session):
        self.advance(session)
        self.end(swapped=True)

    def end(self, swapped=False):
        with self.lock:
            if self.pending is not None and not self.discard_pending:
                event = 'catchup_response_after_swap' if swapped else 'catchup_response_discarded'
                self.record(dict(type=event, request_index=self.pending[0],
                                 capture_s=self.pending[1], end_event_s=self.clock()))
                self.discard_pending = True
            self.active = False
            self.session = None
            self.images.clear()
            return self.pending
