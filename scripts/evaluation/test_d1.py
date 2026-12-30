import os
import unittest

from .core import Client
from .d1 import BILLING, check


class D1(unittest.TestCase):
    def test_peak(self):
        answer = {"confidence": 0.75, "probabilities": {"a": 0.75, "b": 0.25}}
        check({"answers": {"question": answer}})
        with self.assertRaises(ValueError):
            check({"answers": {"question": dict(answer, confidence=0.5)}})

    @unittest.skipUnless(
        os.environ.get("D1_SERVER_TEST") == "1", "requires local d1 server"
    )
    def test_server(self):
        client = Client(os.environ.get("D1_SERVER_URL", "http://127.0.0.1:1234"))
        for size in (1, 3):
            with self.subTest(size=size):
                row = client.run(BILLING, size)
                check(row)
                self.assertEqual(row["answers"]["department"]["choice"], "billing")
