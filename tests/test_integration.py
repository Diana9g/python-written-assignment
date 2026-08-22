"""
Integration test for the complete analysis workflow.
"""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.database_manager import DatabaseManager
from src.function_analyzer import FunctionAnalyzer


class TestApplicationIntegration(unittest.TestCase):
    """
    Test cooperation between analysis and database components.
    """

    def setUp(self) -> None:
        """
        Create controlled test data and a temporary database.
        """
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
                "y2": [10.0, 10.0, 10.0],
            }
        )

        self.test_data = pd.DataFrame(
            {
                "x": [1.0],
                "y": [2.0],
            }
        )

        temporary_file = tempfile.NamedTemporaryFile(
            suffix=".db",
            delete=False
        )

        temporary_file.close()

        self.database_path = Path(
            temporary_file.name
        )

    def tearDown(self) -> None:
        """
        Remove the temporary database after the test.
        """
        self.database_path.unlink(
            missing_ok=True
        )

    def test_complete_analysis_and_database_workflow(self) -> None:
        """
        Test function selection, mapping, and database storage.
        """
        analyzer = FunctionAnalyzer(
            self.training_data,
            self.ideal_data
        )

        selected_functions = (
            analyzer.select_ideal_functions()
        )

        mapped_test_data = (
            analyzer.map_test_data(
                self.test_data
            )
        )

        selected_data = (
            analyzer.get_selected_functions_dataframe()
        )

        database_manager = DatabaseManager(
            self.database_path
        )

        database_manager.save_data(
            selected_data,
            "selected_functions"
        )

        database_manager.save_data(
            mapped_test_data,
            "test_results"
        )

        stored_selected = (
            database_manager.read_data(
                "selected_functions"
            )
        )

        stored_results = (
            database_manager.read_data(
                "test_results"
            )
        )

        self.assertEqual(
            selected_functions["y1"]["ideal_function"],
            "y1"
        )

        self.assertEqual(
            len(mapped_test_data),
            1
        )

        self.assertEqual(
            len(stored_selected),
            1
        )

        self.assertEqual(
            len(stored_results),
            1
        )

        database_manager.engine.dispose()


if __name__ == "__main__":
    unittest.main()