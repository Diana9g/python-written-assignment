"""
Unit tests for the DatabaseManager class.

The tests verify that pandas DataFrames can be stored in and
retrieved from a temporary SQLite database.
"""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.database_manager import DatabaseManager
from src.exceptions import DatabaseOperationError


class TestDatabaseManager(unittest.TestCase):
    """
    Test the DatabaseManager class.
    """

    def setUp(self) -> None:
        """
        Create a temporary SQLite database before every test.
        """
        temporary_file = tempfile.NamedTemporaryFile(
            suffix=".db",
            delete=False
        )

        temporary_file.close()

        self.database_path = Path(
            temporary_file.name
        )

        self.database_manager = DatabaseManager(
            self.database_path
        )

    def tearDown(self) -> None:
        """
        Dispose of the database engine and remove the test database.
        """
        self.database_manager.engine.dispose()

        self.database_path.unlink(
            missing_ok=True
        )

    def test_database_manager_creates_engine(self) -> None:
        """
        Test that the database manager creates a SQLAlchemy engine.
        """
        self.assertIsNotNone(
            self.database_manager.engine
        )

    def test_save_and_read_data(self) -> None:
        """
        Test that a DataFrame can be saved and read successfully.
        """
        original_data = pd.DataFrame(
            {
                "x": [1.0, 2.0, 3.0],
                "y": [10.0, 20.0, 30.0],
            }
        )

        self.database_manager.save_data(
            original_data,
            "test_table"
        )

        loaded_data = (
            self.database_manager.read_data(
                "test_table"
            )
        )

        pd.testing.assert_frame_equal(
            original_data,
            loaded_data
        )

    def test_saved_data_has_correct_columns(self) -> None:
        """
        Test that database columns are preserved.
        """
        original_data = pd.DataFrame(
            {
                "training_function": [
                    "y1",
                    "y2",
                ],
                "ideal_function": [
                    "y13",
                    "y24",
                ],
                "least_square": [
                    34.08,
                    33.45,
                ],
            }
        )

        self.database_manager.save_data(
            original_data,
            "selected_functions"
        )

        loaded_data = (
            self.database_manager.read_data(
                "selected_functions"
            )
        )

        self.assertEqual(
            list(loaded_data.columns),
            [
                "training_function",
                "ideal_function",
                "least_square",
            ]
        )

    def test_existing_table_is_replaced(self) -> None:
        """
        Test that saving to an existing table replaces its contents.
        """
        first_data = pd.DataFrame(
            {
                "x": [1.0, 2.0],
                "y": [10.0, 20.0],
            }
        )

        second_data = pd.DataFrame(
            {
                "x": [3.0],
                "y": [30.0],
            }
        )

        self.database_manager.save_data(
            first_data,
            "test_table"
        )

        self.database_manager.save_data(
            second_data,
            "test_table"
        )

        loaded_data = (
            self.database_manager.read_data(
                "test_table"
            )
        )

        self.assertEqual(
            len(loaded_data),
            1
        )

        self.assertAlmostEqual(
            loaded_data.iloc[0]["x"],
            3.0
        )

        self.assertAlmostEqual(
            loaded_data.iloc[0]["y"],
            30.0
        )

    def test_read_missing_table_raises_error(self) -> None:
        """
        Test that reading a missing table raises
        DatabaseOperationError.
        """
        with self.assertRaises(
            DatabaseOperationError
        ):
            self.database_manager.read_data(
                "table_that_does_not_exist"
            )


if __name__ == "__main__":
    unittest.main()