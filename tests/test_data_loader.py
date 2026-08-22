"""
Unit tests for the data loader classes.

The tests verify that CSV datasets are loaded, validated,
normalized, and sorted correctly and that invalid input
produces the expected exceptions.
"""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data_loader import (
    IdealDataLoader,
    TestDataLoader,
    TrainingDataLoader,
)
from src.exceptions import (
    InvalidDataFormatError,
    MissingColumnError,
)


class TestTrainingDataLoader(unittest.TestCase):
    """
    Test the TrainingDataLoader class.
    """

    def create_csv(self, data: pd.DataFrame) -> Path:
        """
        Create a temporary CSV file for a unit test.

        :param data: DataFrame to save as CSV.
        :return: Path to the temporary CSV file.
        """
        temporary_file = tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".csv",
            delete=False,
            newline=""
        )

        temporary_file.close()

        file_path = Path(
            temporary_file.name
        )

        data.to_csv(
            file_path,
            index=False
        )

        self.addCleanup(
            file_path.unlink,
            missing_ok=True
        )

        return file_path

    def test_load_valid_training_data(self) -> None:
        """
        Test that valid training data is loaded successfully.
        """
        data = pd.DataFrame(
            {
                "x": [1.0, 2.0, 3.0],
                "y1": [10.0, 20.0, 30.0],
                "y2": [11.0, 21.0, 31.0],
                "y3": [12.0, 22.0, 32.0],
                "y4": [13.0, 23.0, 33.0],
            }
        )

        file_path = self.create_csv(data)

        loader = TrainingDataLoader(
            file_path
        )

        loaded_data = loader.load_data()

        self.assertEqual(
            loaded_data.shape,
            (3, 5)
        )

        self.assertEqual(
            list(loaded_data.columns),
            ["x", "y1", "y2", "y3", "y4"]
        )

    def test_normalize_column_names(self) -> None:
        """
        Test that column names are normalized.
        """
        data = pd.DataFrame(
            {
                " X ": [1.0, 2.0],
                "Y1": [10.0, 20.0],
                "Y2": [11.0, 21.0],
                "Y3": [12.0, 22.0],
                "Y4": [13.0, 23.0],
            }
        )

        file_path = self.create_csv(data)

        loader = TrainingDataLoader(
            file_path
        )

        loaded_data = loader.load_data()

        self.assertEqual(
            list(loaded_data.columns),
            ["x", "y1", "y2", "y3", "y4"]
        )

    def test_training_data_is_sorted_by_x(self) -> None:
        """
        Test that training data is sorted by x-value.
        """
        data = pd.DataFrame(
            {
                "x": [3.0, 1.0, 2.0],
                "y1": [30.0, 10.0, 20.0],
                "y2": [31.0, 11.0, 21.0],
                "y3": [32.0, 12.0, 22.0],
                "y4": [33.0, 13.0, 23.0],
            }
        )

        file_path = self.create_csv(data)

        loader = TrainingDataLoader(
            file_path
        )

        loaded_data = loader.load_data()

        self.assertEqual(
            loaded_data["x"].tolist(),
            [1.0, 2.0, 3.0]
        )

    def test_missing_training_column_raises_error(self) -> None:
        """
        Test that a missing required column raises an error.
        """
        data = pd.DataFrame(
            {
                "x": [1.0, 2.0],
                "y1": [10.0, 20.0],
                "y2": [11.0, 21.0],
                "y3": [12.0, 22.0],
            }
        )

        file_path = self.create_csv(data)

        loader = TrainingDataLoader(
            file_path
        )

        with self.assertRaises(
            MissingColumnError
        ):
            loader.load_data()

    def test_missing_value_raises_error(self) -> None:
        """
        Test that missing values are rejected.
        """
        data = pd.DataFrame(
            {
                "x": [1.0, 2.0],
                "y1": [10.0, None],
                "y2": [11.0, 21.0],
                "y3": [12.0, 22.0],
                "y4": [13.0, 23.0],
            }
        )

        file_path = self.create_csv(data)

        loader = TrainingDataLoader(
            file_path
        )

        with self.assertRaises(
            InvalidDataFormatError
        ):
            loader.load_data()

    def test_non_numeric_value_raises_error(self) -> None:
        """
        Test that non-numeric values are rejected.
        """
        data = pd.DataFrame(
            {
                "x": [1.0, 2.0],
                "y1": [10.0, "invalid"],
                "y2": [11.0, 21.0],
                "y3": [12.0, 22.0],
                "y4": [13.0, 23.0],
            }
        )

        file_path = self.create_csv(data)

        loader = TrainingDataLoader(
            file_path
        )

        with self.assertRaises(
            InvalidDataFormatError
        ):
            loader.load_data()

    def test_duplicate_x_values_raise_error(self) -> None:
        """
        Test that duplicate training x-values are rejected.
        """
        data = pd.DataFrame(
            {
                "x": [1.0, 1.0],
                "y1": [10.0, 20.0],
                "y2": [11.0, 21.0],
                "y3": [12.0, 22.0],
                "y4": [13.0, 23.0],
            }
        )

        file_path = self.create_csv(data)

        loader = TrainingDataLoader(
            file_path
        )

        with self.assertRaises(
            InvalidDataFormatError
        ):
            loader.load_data()

    def test_unexpected_training_column_raises_error(self) -> None:
        """
        Test that unexpected training columns are rejected.
        """
        data = pd.DataFrame(
            {
                "x": [1.0, 2.0],
                "y1": [10.0, 20.0],
                "y2": [11.0, 21.0],
                "y3": [12.0, 22.0],
                "y4": [13.0, 23.0],
                "extra": [100.0, 200.0],
            }
        )

        file_path = self.create_csv(data)

        loader = TrainingDataLoader(
            file_path
        )

        with self.assertRaises(
            InvalidDataFormatError
        ):
            loader.load_data()


class TestTestDataLoader(unittest.TestCase):
    """
    Test the TestDataLoader class.
    """

    def create_csv(self, data: pd.DataFrame) -> Path:
        """
        Create a temporary CSV file for a unit test.

        :param data: DataFrame to save as CSV.
        :return: Path to the temporary CSV file.
        """
        temporary_file = tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".csv",
            delete=False,
            newline=""
        )

        temporary_file.close()

        file_path = Path(
            temporary_file.name
        )

        data.to_csv(
            file_path,
            index=False
        )

        self.addCleanup(
            file_path.unlink,
            missing_ok=True
        )

        return file_path

    def test_load_valid_test_data(self) -> None:
        """
        Test that valid test data is loaded successfully.
        """
        data = pd.DataFrame(
            {
                "x": [1.0, 2.0],
                "y": [10.5, 20.5],
            }
        )

        file_path = self.create_csv(data)

        loader = TestDataLoader(
            file_path
        )

        loaded_data = loader.load_data()

        self.assertEqual(
            loaded_data.shape,
            (2, 2)
        )

        self.assertEqual(
            list(loaded_data.columns),
            ["x", "y"]
        )

    def test_duplicate_test_x_values_are_allowed(self) -> None:
        """
        Test that test data may contain repeated x-values.
        """
        data = pd.DataFrame(
            {
                "x": [1.0, 1.0],
                "y": [10.5, 11.5],
            }
        )

        file_path = self.create_csv(data)

        loader = TestDataLoader(
            file_path
        )

        loaded_data = loader.load_data()

        self.assertEqual(
            len(loaded_data),
            2
        )

    def test_missing_test_column_raises_error(self) -> None:
        """
        Test that a missing test-data column is rejected.
        """
        data = pd.DataFrame(
            {
                "x": [1.0, 2.0],
            }
        )

        file_path = self.create_csv(data)

        loader = TestDataLoader(
            file_path
        )

        with self.assertRaises(
            MissingColumnError
        ):
            loader.load_data()

    def test_non_numeric_test_value_raises_error(self) -> None:
        """
        Test that non-numeric test values are rejected.
        """
        data = pd.DataFrame(
            {
                "x": [1.0, 2.0],
                "y": [10.5, "invalid"],
            }
        )

        file_path = self.create_csv(data)

        loader = TestDataLoader(
            file_path
        )

        with self.assertRaises(
            InvalidDataFormatError
        ):
            loader.load_data()


class TestIdealDataLoader(unittest.TestCase):
    """
    Test the IdealDataLoader class.
    """

    def create_csv(self, data: pd.DataFrame) -> Path:
        """
        Create a temporary CSV file for a unit test.

        :param data: DataFrame to save as CSV.
        :return: Path to the temporary CSV file.
        """
        temporary_file = tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".csv",
            delete=False,
            newline=""
        )

        temporary_file.close()

        file_path = Path(
            temporary_file.name
        )

        data.to_csv(
            file_path,
            index=False
        )

        self.addCleanup(
            file_path.unlink,
            missing_ok=True
        )

        return file_path

    def test_load_valid_ideal_data(self) -> None:
        """
        Test that an ideal dataset with y1 through y50 is accepted.
        """
        data = {
            "x": [1.0, 2.0]
        }

        for index in range(1, 51):
            data[
                "y{}".format(index)
            ] = [
                float(index),
                float(index + 1),
            ]

        data_frame = pd.DataFrame(data)

        file_path = self.create_csv(
            data_frame
        )

        loader = IdealDataLoader(
            file_path
        )

        loaded_data = loader.load_data()

        self.assertEqual(
            loaded_data.shape,
            (2, 51)
        )

        self.assertIn(
            "y50",
            loaded_data.columns
        )

    def test_missing_ideal_column_raises_error(self) -> None:
        """
        Test that an ideal dataset missing one function is rejected.
        """
        data = {
            "x": [1.0, 2.0]
        }

        for index in range(1, 50):
            data[
                "y{}".format(index)
            ] = [
                float(index),
                float(index + 1),
            ]

        data_frame = pd.DataFrame(data)

        file_path = self.create_csv(
            data_frame
        )

        loader = IdealDataLoader(
            file_path
        )

        with self.assertRaises(
            MissingColumnError
        ):
            loader.load_data()

    def test_duplicate_ideal_x_values_raise_error(self) -> None:
        """
        Test that duplicate ideal x-values are rejected.
        """
        data = {
            "x": [1.0, 1.0]
        }

        for index in range(1, 51):
            data[
                "y{}".format(index)
            ] = [
                float(index),
                float(index + 1),
            ]

        data_frame = pd.DataFrame(data)

        file_path = self.create_csv(
            data_frame
        )

        loader = IdealDataLoader(
            file_path
        )

        with self.assertRaises(
            InvalidDataFormatError
        ):
            loader.load_data()


if __name__ == "__main__":
    unittest.main()