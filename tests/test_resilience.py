import pytest

from servepat.providers import FakeProvider, LLMProvider, ProviderError
from servepat.resilience import CircuitBreaker, FaultyProvider, Policy, ResilientCaller, SimClock, TokenBucket


def test_fake_provider_is_deterministic_and_matches_protocol():
    p = FakeProvider()
    assert isinstance(p, LLMProvider)
    assert p.complete("x").text == p.complete("x").text


def test_token_bucket_waits_when_empty():
    c = SimClock()
    b = TokenBucket(rate=2.0, capacity=2, clock=c)
    assert b.acquire() == 0 and b.acquire() == 0
    assert b.acquire() == pytest.approx(0.5)
    assert c.now() == pytest.approx(0.5)


def test_breaker_opens_and_half_opens():
    c = SimClock()
    br = CircuitBreaker(c, failure_threshold=2, reset_after_s=1.0)
    br.record_failure()
    br.record_failure()
    assert br.state == "open" and not br.allow()
    c.sleep(1.0)
    assert br.allow() and br.state == "half_open"
    br.record_failure()
    assert br.state == "open" and br.times_opened == 2


def test_timeout_cuts_spikes():
    c = SimClock()
    p = FaultyProvider("p", c, error_rate=0.0, spike_rate=1.0, spike_s=10.0)
    with pytest.raises(ProviderError):
        p.complete("x", timeout_s=2.0)
    assert c.now() == pytest.approx(2.0)


def test_retry_recovers():
    c = SimClock()
    primary = FaultyProvider("p", c, error_rate=0.5, spike_rate=0.0, seed=1)
    r = ResilientCaller(primary, c, Policy(max_attempts=6), seed=1)
    assert sum(r.complete("x").ok for _ in range(50)) >= 45


def test_breaker_and_fallback_cover_outage():
    c = SimClock()
    dead = FaultyProvider("p", c, error_rate=1.0)
    fb = FaultyProvider("fb", c, error_rate=0.0, spike_rate=0.0)
    caller = ResilientCaller(dead, c, Policy(max_attempts=3, use_breaker=True, use_fallback=True), fallback=fb)
    res = [caller.complete("x") for _ in range(20)]
    assert all(x.ok and x.served_by == "fb" for x in res)
    assert dead.calls < 20 * 3  # the breaker stopped us hammering the dead provider
