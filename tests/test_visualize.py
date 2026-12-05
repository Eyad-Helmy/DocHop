import importlib.util
import sys
from pathlib import Path

import pytest


def test_blast_radius_follows_calls_inheritance_and_definitions(tmp_path, monkeypatch):
    pytest.importorskip("networkx")
    pytest.importorskip("matplotlib")

    visualize_path = Path(__file__).parents[1] / "visualize.py"
    monkeypatch.setattr(sys, "argv", [str(visualize_path), str(tmp_path), "--no-image"])
    spec = importlib.util.spec_from_file_location("codearchguard_test_visualize", visualize_path)
    visualize = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(visualize)

    sample = Path(__file__).parent / "fixtures" / "sample_repo"
    graph = visualize.extract_graph(sample, use_jedi=False)
    plotted = visualize.build_nx_graph(graph)
    assert plotted.has_edge("shop.billing.make_item", "shop.models.DiscountedItem", visualize.EdgeKind.CALLS)
    assert plotted.has_edge("shop.billing.make_item", "shop.models.Item.__init__", visualize.EdgeKind.INITIALIZES)
    assert "shop.billing.checkout" in visualize.compute_graph_blast_radius(graph, "shop.models.Item")
