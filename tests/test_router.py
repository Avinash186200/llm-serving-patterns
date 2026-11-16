from servepat.datasets import router_dataset
from servepat.router import Router, TierClassifier, rule_route, simulated_call


def test_rules():
    assert rule_route("hello there") == "small"
    assert rule_route("summarise this email") == "medium"
    assert rule_route("prove the algorithm terminates") == "large"
    assert rule_route("write me a poem") is None


def test_router_falls_back_to_large_without_classifier():
    d = Router(None).route("write me a poem")
    assert (d.tier, d.stage) == ("large", "fallback")


def test_classifier_learns_and_low_confidence_falls_back():
    train, test = router_dataset(11, per_tier=60)
    clf = TierClassifier().fit([x.text for x in train], [x.tier for x in train])
    acc = sum(Router(clf, 0.0, use_rules=False).route(x.text).tier == x.tier for x in test) / len(test)
    assert acc > 0.5  # well above the 1/3 chance level
    assert Router(clf, min_confidence=1.01, use_rules=False).route("write me a poem").stage == "fallback"


def test_split_sizes():
    train, test = router_dataset(11)
    assert len(train) == 600 and len(test) == 300


def test_simulated_cost_ordering():
    costs = [simulated_call(t, 100, 100)[0] for t in ("small", "medium", "large")]
    assert costs == sorted(costs)
