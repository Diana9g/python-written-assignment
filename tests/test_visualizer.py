"""
Unit tests for the FunctionVisualizer class.

The tests verify that the visualizer creates a Bokeh HTML file,
includes the expected visualization content, and handles invalid
visualization input correctly.
"""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.exceptions import VisualizationError
from src.visualizer import FunctionVisualizer


class TestFunctionVisualizer(unittest.TestCase):
    """
    Test the FunctionVisualizer class.
    """

    def setUp(self) -> None:
        """
        Create small controlled datasets before every test.
        """
        self.temporary_directory = (
            tempfile.TemporaryDirectory()
        )

        self.output_path = (
            Path(self.temporary_directory.name)
            / "visualization.html"
        )

        self.training_data = pd.DataFrame(
            {
                "x": [0.0, 1.0, 2.0],
                "y1": [1.0, 2.0, 3.0],
            }
        )

        self.ideal_data = pd.DataFrame(
            {
                "x": [0.0, 1.0, 2.0],
                "y1": [1.0, 2.0, 3.0],
            }
        )

        self.test_data = pd.DataFrame(
            {
                "x": [0.0, 1.0, 2.0],
                "y": [1.1, 2.0, 8.0],
            }
        )

        self.selected_functions = {
            "y1": {
                "ideal_function": "y1",
                "least_square": 0.0,
                "maximum_deviation": 0.0,
                "allowed_deviation": 0.0,
            }
        }

        self.mapped_test_data = pd.DataFrame(
            {
                "x": [1.0],
                "y": [2.0],
                "delta_y": [0.0],
                "ideal_function": ["y1"],
            }
        )

        self.visualizer = FunctionVisualizer(
            self.output_path
        )

    def tearDown(self) -> None:
        """
        Remove the temporary directory after every test.
        """
        self.temporary_directory.cleanup()

    def test_visualization_file_is_created(self) -> None:
        """
        Test that the visualizer creates an HTML output file.
        """
        self.visualizer.create_visualization(
            self.training_data,
            self.ideal_data,
            self.test_data,
            self.selected_functions,
            self.mapped_test_data
        )

        self.assertTrue(
            self.output_path.exists()
        )

    def test_visualization_file_is_not_empty(self) -> None:
        """
        Test that the generated HTML file contains data.
        """
        self.visualizer.create_visualization(
            self.training_data,
            self.ideal_data,
            self.test_data,
            self.selected_functions,
            self.mapped_test_data
        )

        self.assertGreater(
            self.output_path.stat().st_size,
            0
        )

    def test_visualization_contains_bokeh_content(self) -> None:
        """
        Test that the generated file contains Bokeh HTML content.
        """
        self.visualizer.create_visualization(
            self.training_data,
            self.ideal_data,
            self.test_data,
            self.selected_functions,
            self.mapped_test_data
        )

        html_content = self.output_path.read_text(
            encoding="utf-8"
        )

        self.assertIn(
            "Bokeh",
            html_content
        )

        self.assertIn(
            "Training y1 and Ideal y1",
            html_content
        )

    def test_visualization_contains_complete_test_dataset(self) -> None:
        """
        Test that the complete original test dataset is visualized.
        """
        self.visualizer.create_visualization(
            self.training_data,
            self.ideal_data,
            self.test_data,
            self.selected_functions,
            self.mapped_test_data
        )

        html_content = self.output_path.read_text(
            encoding="utf-8"
        )

        self.assertIn(
            "Complete Test Dataset",
            html_content
        )

        self.assertIn(
            "All test data",
            html_content
        )

    def test_empty_selected_functions_raises_error(self) -> None:
        """
        Test that visualization without selected functions fails.
        """
        with self.assertRaises(
            VisualizationError
        ):
            self.visualizer.create_visualization(
                self.training_data,
                self.ideal_data,
                self.test_data,
                {},
                self.mapped_test_data
            )


if __name__ == "__main__":
    unittest.main()