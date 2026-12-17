"""Run with python -m unittest discover -s tests from the node pack directory."""
import json
import unittest

from generate.prompt import HEADER, VISION, header, prompt


class BoundingBoxTests(unittest.TestCase):
    def test_existing_inputs(self):
        self.assertEqual(header(), HEADER)
        self.assertEqual(header("flat", False, 120, (0.0, 0.0, 0.0)),
                         {**HEADER, "form": "flat", "largest_dimension": 120})

    def test_three_dimensions_for_either_input(self):
        head = header(dimensions=(65.0, 70.5, 110.0))
        self.assertNotIn("largest_dimension", head)
        self.assertEqual(json.dumps(head["bbox"], separators=(",", ":")),
                         '{"min":[-32.5,-35.25,-55],"max":[32.5,35.25,55]}')
        for description, views, body in [("A bottle", [], "A bottle"), ("", ["a", "b"], VISION + "\n" + VISION)]:
            parts, _ = prompt("0", description, views, head)
            line = json.dumps(head, separators=(",", ":"))
            self.assertEqual(parts[1], f"<|im_start|>user\n{line}\n\n{body}<|im_end|>\n")

    def test_invalid_sizes(self):
        with self.assertRaises(ValueError):
            header(largest_dimension=100, dimensions=(50, 60, 100))
        for dim in (0, -5, float("inf"), float("nan")):
            with self.subTest(dim=dim), self.assertRaises(ValueError):
                header(dimensions=(5, 7, dim))
