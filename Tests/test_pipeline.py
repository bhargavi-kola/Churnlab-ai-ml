import unittest
import json
import tempfile
import threading
from http.server import ThreadingHTTPServer
from urllib.request import urlopen, Request
from urllib.error import HTTPError
from churnlab.data import make_customers, validate_payload, FEATURES, TARGET
from churnlab.model import partition_data, train_and_evaluate
from app import make_handler
from predict import score_customer
from pathlib import Path
import pandas as pd


class ChurnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_customers(700, 42)
        cls.model, cls.metrics = train_and_evaluate(cls.data)
        cls.bundle = {"pipeline": cls.model, "threshold": cls.metrics["threshold"]}

    def test_deterministic_data_and_missing_records(self):
        pd.testing.assert_frame_equal(self.data, make_customers(700, 42))
        self.assertTrue(self.data[FEATURES].isna().any().any())
        self.assertEqual(set(self.data[TARGET]), {0, 1})

    def test_disjoint_partitions_and_no_leakage_columns(self):
        train, validation, test = partition_data(self.data)
        ids = [set(part.customer_id) for part in (train, validation, test)]
        self.assertFalse(ids[0] & ids[1] or ids[1] & ids[2] or ids[0] & ids[2])
        self.assertEqual(sum(map(len, ids)), len(self.data))
        self.assertNotIn(TARGET, FEATURES)
        self.assertNotIn("customer_id", FEATURES)
        self.assertEqual(list(self.model.feature_names_in_), FEATURES)

    def test_scores_and_confusion_matrix(self):
        m = self.metrics["test"]
        self.assertTrue(0 <= m["roc_auc"] <= 1)
        self.assertTrue(0 <= m["f1"] <= 1)
        self.assertEqual(sum(sum(row) for row in m["confusion_matrix"]), m["n"])
        probability = score_customer(self.bundle, {"tenure_months": 1, "contract": "Monthly"})
        self.assertTrue(0 <= probability["churn_probability"] <= 1)
        self.assertEqual(probability["risk_flag"], probability["churn_probability"] >= self.metrics["threshold"])

    def test_invalid_inputs(self):
        for payload in ({"tenure_months": -5}, {"contract": "bad"}, {}, {"churn_next_month": 1},
                        {"late_payments": 2.5}, {"monthly_charge": "nan"}):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    validate_payload(payload)

    def test_http_entry_points(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.bundle, self.metrics))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            with urlopen(base + "/", timeout=4) as response:
                self.assertIn(b"Customer Risk Explorer", response.read())
            with urlopen(base + "/metrics", timeout=4) as response:
                self.assertEqual(json.load(response)["selected_model"], self.metrics["selected_model"])
            req = Request(base + "/predict", data=b'{"tenure_months": 12, "autopay": "No"}',
                          headers={"Content-Type": "application/json"}, method="POST")
            with urlopen(req, timeout=4) as response:
                self.assertIn("churn_probability", json.load(response))
            bad = Request(base + "/predict", data=b'{"tenure_months": -1}',
                          headers={"Content-Type": "application/json"}, method="POST")
            with self.assertRaises(HTTPError) as cm:
                urlopen(bad, timeout=4)
            self.assertEqual(cm.exception.code, 400)
        finally:
            server.shutdown(); server.server_close(); thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
