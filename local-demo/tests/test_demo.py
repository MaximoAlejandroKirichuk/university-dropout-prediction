"""HTTP behavior and independent notebook replay for the two fictional profiles."""
import contextlib
import io
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
from threading import Thread
import unittest

from server import create_server

NOTEBOOK = Path(__file__).resolve().parents[2] / "TP_Desercion_Grupo2.ipynb"
MODELS = {"first-semester": "Temprano", "two-semesters": "Completo"}
EXAMPLES = ("profile-a", "profile-b")


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = create_server(port=0)
        cls.base = "/api/predictions"
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def request(self, suffix, method="GET", data=None):
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        try:
            conn.request(method, self.base + suffix, body=data)
            with conn.getresponse() as response:
                return response.status, json.load(response)
        finally:
            conn.close()

    def estimate(self, model, example):
        status, payload = self.request(f"/{model}/{example}")
        self.assertEqual(status, 200)
        self.assertEqual(set(payload), {"example_id", "model", "dropout_estimate"})
        self.assertEqual((payload["model"], payload["example_id"]), (model, example))
        self.assertGreaterEqual(payload["dropout_estimate"], 0)
        self.assertLessEqual(payload["dropout_estimate"], 1)
        return payload["dropout_estimate"]

    def test_serves_both_models_for_both_examples(self):
        for model in MODELS:
            for example in EXAMPLES:
                with self.subTest(model=model, example=example):
                    self.estimate(model, example)

    def test_synthetic_inputs_only_affect_the_model_that_observes_them(self):
        first = "sim-3-12-1-8"
        later = "sim-3-12-5-16"
        changed_early = "sim-6-16-5-16"
        self.assertEqual(self.estimate("first-semester", first),
                         self.estimate("first-semester", later))
        self.assertGreater(self.estimate("two-semesters", first),
                           self.estimate("two-semesters", later))
        self.assertGreater(self.estimate("first-semester", later),
                           self.estimate("first-semester", changed_early))

    def test_unknown_ids_and_extra_input_are_rejected(self):
        for suffix, code, method, data in (
            ("/first-semester/not-an-example", 404, "GET", None),
            ("/unknown/profile-a", 404, "GET", None),
            ("/first-semester/sim-7-12-1-8", 404, "GET", None),
            ("/first-semester/sim-3-11-1-8", 404, "GET", None),
            ("/first-semester/profile-a?name=fictional", 400, "GET", None),
            ("/first-semester/profile-a", 400, "GET", b"{}"),
            ("/first-semester/profile-a", 405, "POST", b"{}"),
        ):
            with self.subTest(suffix=suffix, method=method):
                status, payload = self.request(suffix, method, data)
                self.assertEqual(status, code)
                self.assertEqual(set(payload), {"error"})

    @unittest.skipUnless(os.environ.get("DROPOUT_CSV"), "Set DROPOUT_CSV for notebook parity.")
    def test_independent_notebook_replay_matches_both_endpoints(self):
        import ast
        import pandas as pd
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import (
            accuracy_score, classification_report, f1_score, precision_score,
            recall_score, roc_auc_score,
        )
        from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        cells = json.loads(NOTEBOOK.read_bytes())["cells"]
        ns = dict(pd=pd, LogisticRegression=LogisticRegression, StandardScaler=StandardScaler,
                  train_test_split=train_test_split, accuracy_score=accuracy_score,
                  StratifiedKFold=StratifiedKFold, cross_val_score=cross_val_score,
                  make_pipeline=make_pipeline,
                  classification_report=classification_report, f1_score=f1_score,
                  precision_score=precision_score, recall_score=recall_score,
                  roc_auc_score=roc_auc_score, df=pd.read_csv(os.environ["DROPOUT_CSV"], sep=";"))
        # Omit plots, notebook UI, extended CV search, and unrelated Keras/PyCaret runs.
        # Compile the original source statements, independently of the demo trainer.
        def replay(index, size=None):
            program = ast.parse("".join(cells[index]["source"]))
            if size is not None:
                program.body = program.body[:size]
            exec(compile(program, f"{NOTEBOOK.name}:cell-{index}", "exec"), ns)

        with contextlib.redirect_stdout(io.StringIO()) as output:
            replay(6)
            replay(8)
            replay(12, 4)
            replay(14, 4)
            replay(18)
            replay(20, 2)
            replay(28)

        table = next("".join(o["data"]["text/plain"]) for o in cells[26]["outputs"]
                     if "text/plain" in o.get("data", {}) and
                     "RegLog Temprano" in "".join(o["data"]["text/plain"]))
        for model, label in MODELS.items():
            expected = re.search(rf"RegLog {label}\s+([\d.\s]+)", table)[1].split()
            self.assertEqual([f"{v:.3f}" for v in ns["resultados"][f"RegLog {label}"].values()],
                             expected)
            rows = ns["nuevos"][ns["conjuntos"][label]]
            probabilities = ns["logreg"][label].predict_proba(ns["esc"][label].transform(rows))[:, 1]
            for example, probability in zip(EXAMPLES, probabilities, strict=True):
                with self.subTest(model=model, profile=example):
                    self.assertAlmostEqual(self.estimate(model, example), probability, places=12)
        self.assertIn("6%", output.getvalue())
        self.assertIn("100%", output.getvalue())


if __name__ == "__main__":
    unittest.main()
