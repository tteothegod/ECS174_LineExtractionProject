import os
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from make_figures import generate_report_figure


class Role4FigureTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.outputs_dir = os.path.join(self.temp_dir.name, "outputs")
        self.figures_dir = os.path.join(self.temp_dir.name, "figures")
        self.image_id = "test/example"
        self.image = np.zeros((8, 8, 3), dtype=np.float32)
        self.mask = np.zeros((8, 8), dtype=np.uint8)
        self.mask[2, 3] = 1

    def _write_prediction(self, method):
        directory = os.path.join(self.outputs_dir, method, "full")
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "test_example.png")
        prediction = np.full((8, 8), 255, dtype=np.uint8)
        prediction[2, 3] = 0
        self.assertTrue(cv2.imwrite(path, prediction))

    @patch("make_figures.load_pair")
    def test_creates_figure_when_both_predictions_exist(self, load_pair):
        load_pair.return_value = (self.image, self.mask)
        self._write_prediction("canny")
        self._write_prediction("unet")

        result = generate_report_figure(
            self.image_id,
            outputs_dir=self.outputs_dir,
            figures_dir=self.figures_dir,
        )

        self.assertEqual(
            result, os.path.join(self.figures_dir, "full_test_example.png")
        )
        self.assertTrue(os.path.isfile(result))
        load_pair.assert_called_once_with(self.image_id, None)

    @patch("make_figures.load_pair")
    def test_missing_prediction_is_an_error(self, load_pair):
        load_pair.return_value = (self.image, self.mask)

        with self.assertRaisesRegex(FileNotFoundError, "canny prediction"):
            generate_report_figure(
                self.image_id,
                outputs_dir=self.outputs_dir,
                figures_dir=self.figures_dir,
            )

    @patch("make_figures.load_pair")
    def test_rejects_prediction_with_wrong_dimensions(self, load_pair):
        load_pair.return_value = (self.image, self.mask)
        directory = os.path.join(self.outputs_dir, "canny", "full")
        os.makedirs(directory, exist_ok=True)
        cv2.imwrite(
            os.path.join(directory, "test_example.png"),
            np.zeros((4, 4), dtype=np.uint8),
        )

        with self.assertRaisesRegex(ValueError, "expected"):
            generate_report_figure(
                self.image_id,
                outputs_dir=self.outputs_dir,
                figures_dir=self.figures_dir,
            )


if __name__ == "__main__":
    unittest.main()
