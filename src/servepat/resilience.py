"""Resilience building blocks: token bucket, retry with backoff + jitter,
timeout, circuit breaker and fallback model.

Time comes from a Clock object. Benchmarks use SimClock, so a run with
thousands of "seconds" of latency finishes instantly and is reproducible.
Production code would pass RealClock.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

from .providers import Completion, ProviderError, ProviderTimeout
from .tokens import count_tokens


class RealClock:
    def now(self) -> float:
        return time.monotonic()

    def sleep(self, s: float) -> None:
        if s > 0:
            time.sleep(s)


class SimClock:
    def __init__(self):
        self.t = 0.0

    def now(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        if s > 0:
            self.t += s


class TokenBucket:
    """capacity tokens, refilled at rate tokens/second. acquire() waits."""

    def __init__(self, rate: float, capacity: float, clock):
        self.rate, self.capacity, self.clock = rate, capacity, clock
        self.tokens = capacity
        self.last = clock.now()
        self.waited_s = 0.0

    def _refill(self) -> None:
        now = self.clock.now()
        self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
        self.last = now

    def try_acquire(self, n: float = 1.0) -> bool:
        self._refill()
        if self.tokens >= n:
            self.tokens -= n
            return True
        return False

    def acquire(self, n: float = 1.0) -> float:
        self._refill()
        wait = 0.0
        if self.tokens < n:
            wait = (n - self.tokens) / self.rate
            self.clock.sleep(wait)
            self._refill()
        self.tokens -= n
        self.waited_s += wait
        return wait


class CircuitBreaker:
    """closed -> open after `failure_threshold` consecutive failures;
    open -> half_open after `reset_after_s`; one trial call decides."""

    def __init__(self, clock, failure_threshold: int = 5, reset_after_s: float = 5.0):
        self.clock = clock
        self.failure_threshold = failure_threshold
        self.reset_after_s = reset_after_s
        self.state = "closed"
        self.failures = 0
        self.opened_at = 0.0
        self.times_opened = 0

    def allow(self) -> bool:
        if self.state == "open" and self.clock.now() - self.opened_at >= self.reset_after_s:
            self.state = "half_open"
        return self.state != "open"

    def record_success(self) -> None:
        self.state, self.failures = "closed", 0

    def record_failure(self) -> None:
        self.failures += 1
        if self.state == "half_open" or self.failures >= self.failure_threshold:
            if self.state != "open":
                self.times_opened += 1
            self.state, self.opened_at = "open", self.clock.now()


class FaultyProvider:
    """Fake provider that injects faults, on a simulated clock.

    error_rate: chance a call fails fast with an error.
    spike_rate: chance a call takes `spike_s` instead of the normal latency.
    outages: list of (start_s, end_s) windows where every call fails.
    """

    def __init__(self, name, clock, *, base_latency_s=0.5, jitter_s=0.2, error_rate=0.1,
                 spike_rate=0.05, spike_s=8.0, error_latency_s=0.05, outages=(), seed=0):
        self.name, self.clock = name, clock
        self.base_latency_s, self.jitter_s = base_latency_s, jitter_s
        self.error_rate, self.spike_rate, self.spike_s = error_rate, spike_rate, spike_s
        self.error_latency_s = error_latency_s
        self.outages = list(outages)
        self.rng = random.Random(seed)
        self.calls = 0

    def complete(self, prompt: str, *, timeout_s: float | None = None) -> Completion:
        self.calls += 1
        now = self.clock.now()
        u_err, u_spike, u_lat = self.rng.random(), self.rng.random(), self.rng.random()
        in_outage = any(a <= now < b for a, b in self.outages)
        if in_outage or u_err < self.error_rate:
            self.clock.sleep(self.error_latency_s)
            raise ProviderError(f"{self.name}: injected error")
        lat = self.spike_s if u_spike < self.spike_rate else self.base_latency_s + u_lat * self.jitter_s
        if timeout_s is not None and lat > timeout_s:
            self.clock.sleep(timeout_s)
            raise ProviderTimeout(f"{self.name}: timed out after {timeout_s}s")
        self.clock.sleep(lat)
        text = f"[{self.name}] ok"
        return Completion(text, self.name, count_tokens(prompt), count_tokens(text), lat)


@dataclass
class Policy:
    timeout_s: float | None = 2.0
    max_attempts: int = 1           # 1 = no retry
    backoff_base_s: float = 0.2
    backoff_cap_s: float = 4.0
    use_breaker: bool = False
    use_fallback: bool = False


@dataclass
class CallResult:
    ok: bool
    latency_s: float
    attempts: int
    served_by: str | None
    errors: list[str] = field(default_factory=list)


class ResilientCaller:
    def __init__(self, primary, clock, policy: Policy, *, fallback=None, limiter: TokenBucket | None = None,
                 breaker: CircuitBreaker | None = None, seed: int = 0):
        self.primary, self.fallback, self.clock, self.policy = primary, fallback, clock, policy
        self.limiter = limiter
        self.breaker = breaker if breaker is not None else (CircuitBreaker(clock) if policy.use_breaker else None)
        self.rng = random.Random(seed)

    def _backoff(self, attempt: int) -> float:
        """Full jitter: uniform(0, min(cap, base * 2**attempt))."""
        return self.rng.uniform(0, min(self.policy.backoff_cap_s, self.policy.backoff_base_s * 2**attempt))

    def _call(self, provider, prompt: str):
        if self.limiter:
            self.limiter.acquire()
        return provider.complete(prompt, timeout_s=self.policy.timeout_s)

    def complete(self, prompt: str) -> CallResult:
        t0 = self.clock.now()
        errors, attempts = [], 0
        for attempt in range(self.policy.max_attempts):
            if self.breaker and not self.breaker.allow():
                errors.append("breaker_open")
                break
            attempts += 1
            try:
                self._call(self.primary, prompt)
                if self.breaker:
                    self.breaker.record_success()
                return CallResult(True, self.clock.now() - t0, attempts, self.primary.name, errors)
            except ProviderError as e:
                errors.append(type(e).__name__)
                if self.breaker:
                    self.breaker.record_failure()
                if attempt + 1 < self.policy.max_attempts:
                    self.clock.sleep(self._backoff(attempt))
        if self.policy.use_fallback and self.fallback is not None:
            attempts += 1
            try:
                self._call(self.fallback, prompt)
                return CallResult(True, self.clock.now() - t0, attempts, self.fallback.name, errors)
            except ProviderError as e:
                errors.append("fallback_" + type(e).__name__)
        return CallResult(False, self.clock.now() - t0, attempts, None, errors)
