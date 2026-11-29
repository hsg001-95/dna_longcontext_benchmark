import os
import sys
import unittest
from unittest.mock import patch
import torch

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
APP_DIR = os.path.join(ROOT_DIR, "app")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import app as demo_app


class TestDNABenchmarkApp(unittest.TestCase):
    def test_validate_sequence_sanitization(self):
        cleaned, err = demo_app.validate_sequence("  acgt\n\t nN \r\n ")
        self.assertIsNone(err)
        self.assertEqual(cleaned, "ACGTNN")

    def test_validate_sequence_empty(self):
        for bad in ["", "   \n\t  ", None]:
            cleaned, err = demo_app.validate_sequence(bad)
            self.assertIsNone(cleaned)
            self.assertIn("Please enter a DNA sequence", err)

    def test_validate_sequence_invalid_chars(self):
        cleaned, err = demo_app.validate_sequence("ACGTXYZ123")
        self.assertIsNone(cleaned)
        self.assertIn("Invalid characters detected", err)
        self.assertIn("X", err)

    def test_validate_sequence_over_length(self):
        over_seq = "A" * (demo_app.MAX_SEQ_LEN + 1)
        cleaned, err = demo_app.validate_sequence(over_seq)
        self.assertIsNone(cleaned)
        self.assertIn("exceeds the", err)
        self.assertIn(f"{demo_app.MAX_SEQ_LEN:,}", err)

    def test_reverse_complement_correctness(self):
        self.assertEqual(demo_app.reverse_complement("AAACCCGGGTTTN"), "NAAACCCGGGTTT")
        self.assertEqual(demo_app.reverse_complement("AACGTT"), "AACGTT")

    def test_compute_seq_stats(self):
        stats = demo_app.compute_seq_stats("GGCCAA")
        self.assertIn("6 / 32,768 bp", stats)
        self.assertIn("66.7%", stats)

    def test_predict_sequence_invalid_input_no_crash(self):
        err_html, pred_html, rc_html = demo_app.predict_sequence(
            "ACGTXYZ",
            "Promoter Detection (promoter_all)",
            "HyenaDNA 32k (Long Convolution)",
        )
        self.assertIn("Input Validation Error", err_html)
        self.assertIn("Awaiting DNA sequence", pred_html)

    @patch("torch.cuda.is_available", return_value=False)
    def test_caduceus_cpu_fallback(self, _mock_cuda):
        err_html, pred_html, rc_html = demo_app.predict_sequence(
            "ACGT" * 250,
            "Enhancer Detection (enhancers)",
            "Caduceus-PS 131k (BiMamba RC-Equivariant)",
        )
        self.assertEqual(err_html, "")
        self.assertIn("CPU Fallback: Precomputed Results Displayed", pred_html)
        self.assertIn("0.4821", pred_html)

    @patch.object(demo_app, "load_model_cached")
    @patch.object(demo_app, "infer_one")
    def test_predict_sequence_valid_1k_mocked_model(self, mock_infer, mock_load):
        mock_load.return_value = ((object(), object(), "cpu", "Mock checkpoint loaded", 32768), None)
        mock_infer.side_effect = [(1, 0.9123), (1, 0.9080)]

        err_html, pred_html, rc_html = demo_app.predict_sequence(
            "ACGT" * 250,
            "Promoter Detection (promoter_all)",
            "HyenaDNA 32k (Long Convolution)",
        )
        self.assertEqual(err_html, "")
        self.assertIn("Positive (Active Regulatory Element)", pred_html)
        self.assertIn("0.9123", pred_html)
        self.assertIn("CONSISTENT (Strand-Invariant Match)", rc_html)
        self.assertIn("1,000 bp", rc_html)

    def test_results_table_and_figure_artifacts(self):
        df = demo_app.get_results_dataframe()
        self.assertEqual(len(df), 6)
        self.assertIn("MCC (Mean ± Std)", df.columns)

        fig_path = demo_app.get_comparison_plot_path()
        self.assertIsNotNone(fig_path)
        self.assertTrue(os.path.exists(fig_path))

    def test_parquet_explorer(self):
        files = demo_app.list_parquet_files()
        self.assertEqual(len(files), 18)
        summary, df = demo_app.inspect_parquet_predictions(files[0], "All Samples (Top 50)")
        self.assertIn("Test Accuracy", summary)
        self.assertLessEqual(len(df), 50)

    def test_gradio_blocks_builds_cleanly(self):
        demo = demo_app.build_demo()
        self.assertIsNotNone(demo)

    @patch("torch.cuda.is_available", return_value=False)
    @patch.object(demo_app, "load_model_cached")
    @patch.object(demo_app, "infer_one")
    def test_compare_models_side_by_side(self, mock_infer, mock_load, _mock_cuda):
        def fake_load(model_key, task_name, allow_download=False):
            if model_key == "caduceus_ps":
                return None, "CPU fallback message"
            return (object(), object(), "cpu", "Mock active", 32768), None

        mock_load.side_effect = fake_load
        mock_infer.side_effect = [(1, 0.85), (1, 0.84), (0, 0.25), (0, 0.26)]

        all_labels = [v["label"] for v in demo_app.MODEL_SPECS.values()]
        err_html, grid_html = demo_app.compare_models_side_by_side(
            "ACGT" * 250,
            "Promoter Detection (promoter_all)",
            all_labels,
            progress=None,
        )
        self.assertEqual(err_html, "")
        self.assertIn("NT v2 100M", grid_html)
        self.assertIn("HyenaDNA 32k", grid_html)
        self.assertIn("CPU Fallback (Precomputed Benchmark)", grid_html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
