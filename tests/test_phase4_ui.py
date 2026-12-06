"""Loopback API contracts, with no model downloads or provider connections."""
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.parse import urlencode

from codearchguard import cli
from codearchguard.rag import answer


class PhaseFourUI(unittest.TestCase):
    def setUp(self):
        spec = spec_from_file_location("phase4_ui", Path(cli.__file__).with_name("ui-2.py"))
        self.ui = module_from_spec(spec)
        sys.modules[spec.name] = self.ui
        spec.loader.exec_module(self.ui)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "warehouse"
        self.root.mkdir()
        for module in ("catalog", "stock"):
            (self.root / (module+".py")).write_text("def refresh(): return 1\ndef run(): return refresh()\n")
        self.enter_patch(patch.dict(os.environ, {"PYTHON_DOTENV_DISABLED":"1", "CAG_NEO4J_URI":"",
            "GEMINI_API_KEY":"", "CAG_LLM_MODEL":"gemini/fixture", "LOCALAPPDATA":tmp.name}))
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self.ui.CodeArchGuardHTTPHandler)
        Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.query = "/api/analyze?" + urlencode({"repo":str(self.root), "use_jedi":"false"})
        self.overview = self.http(self.query)[1]

    def enter_patch(self, p):
        self.addCleanup(p.stop)
        return p.start()

    def http(self, path, payload=None, headers=None):
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        try:
            conn.request("POST" if payload else "GET", path, json.dumps(payload) if payload else None,
                         headers or {"Content-Type":"application/json"})
            res = conn.getresponse()
            raw = res.read()
            return res.status, json.loads(raw) if "application/json" in res.getheader("Content-Type") else raw
        finally:
            conn.close()

    def ask(self, question="Who calls refresh?", **options):
        return self.http("/api/ask", dict(repo=self.overview["repo_path"],question=question,**options))[1]

    def test_clarification_and_missing_key(self):
        asked = self.ask()
        self.assertEqual(asked["status"], "clarification")
        self.assertEqual(asked["candidates"], ["catalog.refresh","stock.refresh"])
        skipped = self.ask(clarify=False)
        self.assertTrue(skipped["clarification_skipped"])
        self.assertEqual(skipped["route"], "vector")
        self.assertIsNone(skipped["target"])
        self.assertEqual(skipped["clarification_message"], asked["answer"])
        self.assertTrue(skipped["reason"].startswith("Clarification is off, so this question"))
        self.assertIn("Set GEMINI_API_KEY", skipped["error"])

    def test_resolved_symbols_and_metrics(self):
        for question, symbol in [("Who calls catalog.refresh?", None),("Who calls refresh?", "stock.refresh")]:
            a, b = [self.ask(question, symbol=symbol, clarify=v) for v in (True, False)]
            for k in ("route","answer","target","sources","status","clarification_skipped"):
                self.assertEqual(a[k],b[k])
            self.assertFalse(a["clarification_skipped"])
            self.assertEqual(a["provider_calls"],[])
            source = a["sources"][0]
            self.assertIn("def run():", source["excerpt"])
            self.assertEqual(source["call_line"], 2)
            self.assertEqual(source["owner_symbol"], a["target"].replace(".refresh", ".run"))
            for k in ("raw_answer","rejected_claims","claim_warnings","retrieved_hits","verified_hits",
                      "model_claim_count","scoped_chunk_count","total_chunk_count","timings_ms","elapsed_ms"):
                self.assertIn(k,a)

    def test_overrides_and_limits(self):
        ranked = self.enter_patch(patch.object(answer, "_ranked_answer"))
        def answer_ranked(repo, graph, chunks, question, route, scope, uri, top_k, details, metrics, **options):
            metrics.update(status="answered", verified_hits=2)
            return "Ranked."
        ranked.side_effect = answer_ranked
        r = self.ask("Who calls catalog.refresh?", route="vector", top_k=8, max_hops=1, include_containers=False,
                     neo4j_uri="bolt://localhost:7687", neo4j_user="reader")
        self.assertEqual(r["route"],"vector")
        args, kwargs = ranked.call_args
        self.assertEqual(args[6:8],("bolt://localhost:7687",8))
        self.assertEqual((kwargs["max_hops"],kwargs["include_containers"],kwargs["neo4j_user"]),(1,False,"reader"))
        self.assertEqual(self.ask("Who calls catalog.refresh?",route="hybrid")["route"],"hybrid")
        self.assertEqual(self.ask("Explain catalog.refresh",route="graph")["route"],"graph")
        for options in (dict(top_k=11),dict(route="unknown"),dict(clarify=1),dict(max_hops=-1),
                        dict(include_containers="false"),dict(neo4j_uri="bolt://external.invalid")):
            self.assertIn("error",self.ask(**options))

    def test_overview_graph_and_readiness(self):
        for key in ("nodes","edges","chunks_preview"):
            self.assertNotIn(key,self.overview)
        s = self.http("/api/status")[1]
        self.assertFalse(s["key_present"])
        for k in ("snapshot","model","provider","index"):
            self.assertEqual(set(s["readiness"][k]),{"elapsed_ms","state"})
        symbols = self.http("/api/symbols?q=refresh&limit=1&offset=1")[1]
        self.assertEqual(symbols["symbols"],["stock.refresh"])
        g = self.http("/api/graph?symbol=catalog.refresh&hops=2&max_nodes=2")[1]
        self.assertEqual(set(g["nodes"]),{"catalog.refresh","catalog.run"})
        r = self.http(self.query+"&max_chars=80&include_docs=false")[1]
        self.assertNotEqual(r["snapshot"],self.overview["snapshot"])
        self.assertFalse(any(n.startswith("docchunk:") for n in self.ui.ENGINE.get_active_entry().graph.nodes))
        self.assertIn("Repository changed",self.ask(snapshot=self.overview["snapshot"])["error"])
        for headers in ({"Host":"external.invalid"},{"Origin":"http://external.invalid"}):
            self.assertEqual(self.http("/api/status",headers=headers)[0],403)


    def test_index_warmup_tracks_active_snapshot_and_first_request(self):
        from threading import Event
        from time import monotonic, sleep

        entered, release = Event(), Event()
        def build(chunks, model):
            entered.set()
            if not release.wait(3):
                raise RuntimeError("Test index wait expired")
        index = self.enter_patch(patch("codearchguard.rag.graph_scoped_retriever._global_index_for_snapshot",
                                      side_effect=build))
        self.enter_patch(patch.object(answer, "load_ask_embedder", return_value=object()))
        readiness = self.ui.ENGINE.readiness
        readiness.enabled = True
        entry = self.ui.ENGINE.get_active_entry(refresh=False)
        readiness.warm_index(entry.chunks)
        try:
            self.assertTrue(entered.wait(2))
            self.assertEqual(self.http("/api/status")[1]["readiness"]["index"]["state"], "running")
            self.assertTrue(self.ask("Who calls catalog.refresh?")["cold"])
            self.assertFalse(self.ask("Who calls catalog.refresh?")["cold"])
        finally:
            release.set()
        def wait_done():
            end = monotonic()+3
            while readiness.state()[0]["index"]["state"] != "done" and monotonic() < end:
                sleep(.01)
            self.assertEqual(readiness.state()[0]["index"]["state"], "done")
        wait_done()
        self.http(self.query)
        self.assertEqual(index.call_count,1)
        self.http(self.query+"&include_docs=false")
        wait_done()
        self.assertEqual(index.call_count,2)

