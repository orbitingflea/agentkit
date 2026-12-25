"""Pure Spec T typing state machine (zero I/O, zero locks)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

TypingHave = Literal["on", "off", "?"]
TypingFlight = Literal["idle", "run", "run+again"]


@dataclass(slots=True)
class TypingAutomaton:
    have_map: dict[str, TypingHave] = field(default_factory=dict)
    flight_map: dict[str, TypingFlight] = field(default_factory=dict)

    def have(self, tid: str) -> TypingHave:
        return self.have_map.get(tid, "off")

    def flight(self, tid: str) -> TypingFlight:
        return self.flight_map.get(tid, "idle")

    def stale_threads(self) -> tuple[str, ...]:
        return tuple(sorted(t for t, v in self.have_map.items() if v == "?"))

    def trigger(self, tid: str, *, closed: bool = False) -> bool:
        if closed:
            return False
        idle = tid not in self.flight_map
        self.flight_map[tid] = "run" if idle else "run+again"
        return idle

    def begin_step(self, tid: str, want: bool, *, closed: bool = False) -> bool | None:
        ws: TypingHave = "on" if want else "off"
        if closed or self.have_map.get(tid, "off") == ws:
            self.flight_map.pop(tid, None)
            if not closed and ws == "off":
                self.have_map.pop(tid, None)
            return None
        self.flight_map[tid] = "run"
        return want

    def finish_ok(self, tid: str, sent: bool) -> None:
        if sent:
            self.have_map[tid] = "on"
        else:
            self.have_map.pop(tid, None)

    def finish_error(self, tid: str, *, closed: bool = False) -> bool:
        self.have_map[tid] = "?"
        if not closed and self.flight_map.get(tid) == "run+again":
            return True
        self.flight_map.pop(tid, None)
        return False
