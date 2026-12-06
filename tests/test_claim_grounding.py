"""Regression tests for claim grounding in rag/answer.py.

Natural-language claims that paraphrase the cited code must be accepted.
Questionable wording should be flagged. Fabricated or truncated quotes are rejected.
"""
import json

import pytest

from codearchguard.models import CodeGraph, Edge, EdgeKind, Node, NodeKind
from codearchguard.rag.answer import VERIFICATION_FAILED, _render_claims, _verify_claim

BILLING = '''from shop.models import DiscountedItem

def make_item(p):
    return DiscountedItem(p)

def checkout(p):
    item = make_item(p)
    return helper(item)

def helper(item):
    return item
'''
FIXTURE_BILLING = "def apply_discount(price):\n    return price * 0.9\n\n\ndef checkout(price):\n    return apply_discount(price)\n"
ADR = "# Checkout latency\n\nbilling.checkout must finish within 200 ms.\n"
TEST = "class TestCheckout:\n    def test_discount(self):\n        assert checkout(100) == 90\n"
FLASK = (
    'def get_flashed_messages(with_categories=False, category_filter=()):\n'
    '    flashes = app_ctx._flashes\n'
    '    if flashes is None:\n'
    '        flashes = session.pop("_flashes") if "_flashes" in session else []\n'
    '    if category_filter:\n'
    '        flashes = list(filter(lambda f: f[0] in category_filter, flashes))\n'
    '    return flashes'
)


def claim(text, quotes):
    return {"text": text, "evidence_ids": list(quotes), "quotes": quotes}


ACCEPTED = [
    ("make_item calls DiscountedItem", {"E1": BILLING},
     {"E1": "def make_item(p):\n    return DiscountedItem(p)"}),
    ("The checkout function creates an item using make_item(p) and returns the result of helper(item).",
     {"E1": BILLING}, {"E1": "def checkout(p):\n    item = make_item(p)\n    return helper(item)"}),
    ("shop.models.DiscountedItem is instantiated in the make_item function in shop/billing.py",
     {"E1": BILLING}, {"E1": "return DiscountedItem(p)"}),
    ("The current checkout discount multiplies the price by 0.9",
     {"E1": FIXTURE_BILLING}, {"E1": "def apply_discount(price):\n    return price * 0.9"}),
    ("billing.checkout uses the discount and must finish within 200 ms.",
     {"E1": ADR, "E2": FIXTURE_BILLING},
     {"E1": "billing.checkout must finish within 200 ms.", "E2": "return apply_discount(price)"}),
    ("You should run test_discount, and the checkout ADR sets a timing limit of 200 ms.",
     {"E1": ADR, "E2": TEST},
     {"E1": "billing.checkout must finish within 200 ms.",
      "E2": "def test_discount(self):\n        assert checkout(100) == 90"}),
    ("get_flashed_messages keeps only messages whose category is in category_filter",
     {"E1": FLASK}, {"E1": "flashes = list(filter(lambda f: f[0] in category_filter, flashes))"}),
    ("Inventory reports must complete within 75 ms.",
     {"E1": "Inventory reports must complete within 75 ms. The policy does not explain the threshold."},
     {"E1": "Inventory reports must complete within 75 ms."}),
]

REJECTED = [
    # Quote does not mention the claim at all, and the quantity is invented.
    ("The discount is 50 percent.", {"E1": FIXTURE_BILLING}, {"E1": "def"}),
    ("Returns price * 0.", {"E1": FIXTURE_BILLING}, {"E1": "return price * 0"}),
    ("Returns price + 0.9.", {"E1": FIXTURE_BILLING}, {"E1": "return price * 0.9"}),
    ("checkout must finish within 500 ms", {"E1": ADR}, {"E1": "billing.checkout must finish within 200 ms."}),
    ("checkout must finish within 200 seconds", {"E1": ADR}, {"E1": "billing.checkout must finish within 200 ms."}),
    ("checkout calls apply_tax", {"E1": FIXTURE_BILLING}, {"E1": "return apply_discount(price)"}),
    ("billing.refund calls apply_discount", {"E1": FIXTURE_BILLING}, {"E1": "return apply_discount(price)"}),
    ("checkout does not call apply_discount", {"E1": FIXTURE_BILLING}, {"E1": "return apply_discount(price)"}),
    ("checkout calls apply_discount", {"E1": FIXTURE_BILLING}, {"E1": "return apply_discount(price, 3)"}),
]


@pytest.mark.parametrize("text, excerpts, quotes", ACCEPTED)
def test_paraphrased_claims_grounded_in_their_quotes_are_accepted(text, excerpts, quotes):
    assert _verify_claim(claim(text, quotes), excerpts) == []


@pytest.mark.parametrize("text, excerpts, quotes", REJECTED)
def test_unsupported_claims_are_rejected(text, excerpts, quotes):
    if quotes["E1"] in {"return price * 0", "return apply_discount(price, 3)"}:
        with pytest.raises(ValueError):
            _verify_claim(claim(text, quotes), excerpts)
    else:
        assert _verify_claim(claim(text, quotes), excerpts)


def test_rejected_claims_are_reported_with_a_reason_and_valid_claims_survive():
    excerpts = {"E1": FIXTURE_BILLING}
    good = claim("apply_discount multiplies the price by 0.9", {"E1": "return price * 0.9"})
    bad = claim("checkout calls apply_tax", {"E1": "return apply_tax(price)"})
    rejected = []
    rendered = _render_claims(json.dumps({"claims": [good, bad]}), excerpts, rejected_out=rejected)
    assert "apply_discount multiplies the price by 0.9 [E1]" in rendered
    assert rendered.startswith("Partial answer")
    assert len(rejected) == 1 and rejected[0]["claim"] == bad and "missing" in rejected[0]["reason"]


def test_invalid_claim_is_distinct_from_model_abstention():
    bad = claim("The discount is 50 percent.", {"E1": "return price * 0.5"})
    metrics = {}
    assert _render_claims(json.dumps({"claims": [bad]}), {"E1": FIXTURE_BILLING},
                          metrics=metrics) == VERIFICATION_FAILED
    assert metrics["status"] == "verification_failed" and metrics["model_claim_count"] == 1


def test_paraphrased_quantity_preserved_with_warning():
    item = claim("The discount reduces the price by 10 percent.", {"E1": "return price * 0.9"})
    metrics, visible = {}, []
    rendered = _render_claims(json.dumps({"claims": [item]}), {"E1": FIXTURE_BILLING},
                             metrics=metrics, claims_out=visible)
    assert rendered == f"Unverified claim: {item['text']} [E1]"
    assert metrics["status"] == "unverified"
    assert visible[0]["warnings"] and metrics["claim_warnings"][0]["claim"] == item


def test_docstring_can_use_its_owner_symbol():
    item = claim("get_flashed_messages returns message strings.", {"E1": "Returns message strings."})
    excerpts = {"E1": "Returns message strings."}
    assert _verify_claim(item, excerpts, symbols={"E1": "flask.helpers.get_flashed_messages"}) == []


def test_reverse_call_direction_rejected_against_cited_graph():
    graph = CodeGraph()
    for method in ("checkout", "apply_discount"):
        graph.add_node(Node("billing." + method, NodeKind.FUNCTION, method, "billing.py"))
    graph.add_edge(Edge("billing.checkout", "billing.apply_discount", EdgeKind.CALLS, 6))
    with pytest.raises(ValueError, match="opposite call direction"):
        _verify_claim(claim("apply_discount calls checkout.", {"E1": "return apply_discount(price)"}),
                      {"E1": FIXTURE_BILLING}, symbols={"E1": "billing.checkout"}, graph=graph)


def test_reversed_timing_bound_warns():
    warnings = _verify_claim(claim("Checkout can take at least 200 ms.", {"E1": "within 200 ms"}),
                             {"E1": ADR})
    assert any("opposite direction" in reason for reason in warnings)


@pytest.mark.parametrize("prefix, warns", [("", False), ("    receiver()\n", True)])
def test_guarded_early_return_only_supports_call_skipped_by_the_guard(prefix, warns):
    quote = "if self.is_muted:\n        return []"
    excerpt = "def send(self):\n" + prefix + "    " + quote + "\n    for receiver in self.receivers:\n        receiver()"
    item = claim("If the signal is muted, send returns an empty list and does not invoke any receivers.", {"E1": quote})
    assert bool(_verify_claim(item, {"E1": excerpt})) == warns


def test_equivalent_negation_preserves_positive_claim_warning():
    quote = "if not iscoroutinefunction(receiver):\n    raise RuntimeError()"
    text = "The non-coroutine receiver raises RuntimeError."
    assert _verify_claim(claim(text, {"E1": quote}), {"E1": quote}) == []
    inverted = claim("The coroutine receiver raises RuntimeError.", {"E1": quote})
    assert _verify_claim(inverted, {"E1": quote})


@pytest.mark.parametrize("comparison", ["does not match", "differs from", "mismatches"])
def test_snapshot_inequality_supports_equivalent_wording(comparison):
    quote = ("if (repository_fingerprint(repo, graph.snapshot_options) != graph.content_fingerprint\n"
             "        or _git_snapshot(repo)[0] != graph.commit_hash):")
    text = (f"check_snapshot detects a change if repository_fingerprint(repo, graph.snapshot_options) {comparison} "
            f"graph.content_fingerprint, or _git_snapshot(repo)[0] {comparison} graph.commit_hash.")
    symbols = {"E1": "codearchguard.rag.evidence.check_snapshot"}
    assert _verify_claim(claim(text, {"E1": quote}), {"E1": quote}, symbols=symbols) == []
    inverted = text.replace(comparison, "equals")
    assert any("negation" in reason for reason in _verify_claim(
        claim(inverted, {"E1": quote}), {"E1": quote}, symbols=symbols))
