"""
Load and validate the CSV datasets used by the application.

This module defines a common base loader and specialized loaders
for training data, ideal functions, and test data.
"""

from pathlib import Path

import pandas as pd

from src.exceptions import (
    DataLoadingError,
    InvalidDataFormatError,
    MissingColumnError,
)


class BaseDataLoader(object):
    """
    Provide common functionality for loading and validating CSV files.

    Specialized data loaders inherit this class and implement
    dataset-specific validation rules.
    """

    def __init__(self, file_path: Path) -> None:
        """
        Initialize the data loader.

        :param file_path: Path to the CSV input file.
        """
        self.file_path = Path(file_path)
        self.data: pd.DataFrame | None = None

    def load_data(self) -> pd.DataFrame:
        """
        Load and validate the configured CSV file.

        :return: Validated dataset as pandas DataFrame.
        :raises FileNotFoundError: If the input file does not exist.
        :raises DataLoadingError: If the file cannot be read.
        """
        if not self.file_path.exists():
            raise FileNotFoundError(
                "The input file does not exist: {}".format(
                    self.file_path
                )
            )

        if not self.file_path.is_file():
            raise DataLoadingError(
                "The configured path is not a file: {}".format(
                    self.file_path
                )
            )

        try:
            self.data = pd.read_csv(self.file_path)

        except pd.errors.EmptyDataError as error:
            raise DataLoadingError(
                "The CSV file is empty: {}".format(
                    self.file_path
                )
            ) from error

        except pd.errors.ParserError as error:
            raise DataLoadingError(
                "The CSV file cannot be parsed: {}".format(
                    self.file_path
                )
            ) from error

        except PermissionError as error:
            raise DataLoadingError(
                "Permission denied when reading the file: {}".format(
                    self.file_path
                )
            ) from error

        except Exception as error:
            raise DataLoadingError(
                "The data file could not be loaded: {}".format(
                    error
                )
            ) from error

        self.normalize_column_names()
        self.validate_data()

        return self.data

    def normalize_column_names(self) -> None:
        """
        Normalize column names by removing spaces and using lowercase.

        Example:
        ' X ' becomes 'x'
        'Y1' becomes 'y1'
        """
        if self.data is None:
            raise InvalidDataFormatError(
                "The dataset must be loaded before "
                "column normalization."
            )

        self.data.columns = [
            str(column).strip().lower()
            for column in self.data.columns
        ]

    def validate_common_structure(self) -> None:
        """
        Validate conditions shared by all datasets.

        :raises InvalidDataFormatError:
            If the dataset is empty, contains duplicate columns,
            or contains missing values.
        """
        if self.data is None:
            raise InvalidDataFormatError(
                "The dataset must be loaded before validation."
            )

        if self.data.empty:
            raise InvalidDataFormatError(
                "The dataset does not contain any data rows."
            )

        if self.data.columns.duplicated().any():
            raise InvalidDataFormatError(
                "The dataset contains duplicate column names."
            )

        if self.data.isnull().any().any():
            raise InvalidDataFormatError(
                "The dataset contains missing values."
            )

    def validate_required_columns(
            self,
            required_columns: set[str]) -> None:
        """
        Check whether all required columns are present.

        :param required_columns: Set containing required column names.
        :raises MissingColumnError: If required columns are missing.
        """
        if self.data is None:
            raise InvalidDataFormatError(
                "The dataset must be loaded before "
                "column validation."
            )

        actual_columns = set(self.data.columns)

        missing_columns = (
            required_columns - actual_columns
        )

        if missing_columns:
            missing_column_names = ", ".join(
                sorted(missing_columns)
            )

            raise MissingColumnError(
                "The dataset is missing the following "
                "columns: {}".format(
                    missing_column_names
                )
            )

    def validate_numeric_columns(
            self,
            columns: list[str]) -> None:
        """
        Check whether specified columns contain numeric values.

        :param columns: Names of columns expected to contain numbers.
        :raises InvalidDataFormatError:
            If non-numeric values are detected.
        """
        if self.data is None:
            raise InvalidDataFormatError(
                "The dataset must be loaded before "
                "numeric validation."
            )

        for column in columns:
            converted_values = pd.to_numeric(
                self.data[column],
                errors="coerce"
            )

            if converted_values.isnull().any():
                raise InvalidDataFormatError(
                    "Column '{}' contains non-numeric values.".format(
                        column
                    )
                )

            self.data[column] = converted_values

    def validate_unique_x_values(self) -> None:
        """
        Check whether every x-value occurs only once.

        :raises InvalidDataFormatError:
            If duplicate x-values are detected.
        """
        if self.data is None:
            raise InvalidDataFormatError(
                "The dataset must be loaded before "
                "x-value validation."
            )

        if self.data["x"].duplicated().any():
            raise InvalidDataFormatError(
                "The dataset contains duplicate x-values."
            )

    def sort_by_x(self) -> None:
        """
        Sort the dataset by x-value and reset its index.
        """
        if self.data is None:
            raise InvalidDataFormatError(
                "The dataset must be loaded before sorting."
            )

        self.data = (
            self.data
            .sort_values(by="x")
            .reset_index(drop=True)
        )

    def validate_data(self) -> None:
        """
        Validate dataset-specific requirements.

        Subclasses must implement this method.
        """
        raise NotImplementedError(
            "Subclasses must implement validate_data()."
        )


class TrainingDataLoader(BaseDataLoader):
    """
    Load and validate the training dataset.

    The training dataset must contain one x-column and exactly
    four training-function columns: y1, y2, y3, and y4.
    """

    REQUIRED_COLUMNS = {
        "x",
        "y1",
        "y2",
        "y3",
        "y4",
    }

    def validate_data(self) -> None:
        """
        Validate the training dataset.

        :raises InvalidDataFormatError:
            If the structure of the training data is invalid.
        """
        self.validate_common_structure()

        self.validate_required_columns(
            self.REQUIRED_COLUMNS
        )

        if self.data is None:
            raise InvalidDataFormatError(
                "Training data is not available."
            )

        unexpected_columns = (
            set(self.data.columns)
            - self.REQUIRED_COLUMNS
        )

        if unexpected_columns:
            raise InvalidDataFormatError(
                "The training dataset contains unexpected "
                "columns: {}".format(
                    ", ".join(
                        sorted(unexpected_columns)
                    )
                )
            )

        self.validate_numeric_columns(
            [
                "x",
                "y1",
                "y2",
                "y3",
                "y4",
            ]
        )

        self.validate_unique_x_values()
        self.sort_by_x()


class IdealDataLoader(BaseDataLoader):
    """
    Load and validate the ideal-functions dataset.

    The ideal dataset must contain one x-column and exactly
    fifty ideal-function columns named y1 through y50.
    """

    REQUIRED_COLUMNS = {
        "x"
    } | {
        "y{}".format(index)
        for index in range(1, 51)
    }

    def validate_data(self) -> None:
        """
        Validate the ideal-functions dataset.

        :raises InvalidDataFormatError:
            If the structure of the ideal data is invalid.
        """
        self.validate_common_structure()

        self.validate_required_columns(
            self.REQUIRED_COLUMNS
        )

        if self.data is None:
            raise InvalidDataFormatError(
                "Ideal-function data is not available."
            )

        unexpected_columns = (
            set(self.data.columns)
            - self.REQUIRED_COLUMNS
        )

        if unexpected_columns:
            raise InvalidDataFormatError(
                "The ideal dataset contains unexpected "
                "columns: {}".format(
                    ", ".join(
                        sorted(unexpected_columns)
                    )
                )
            )

        numeric_columns = ["x"]

        for index in range(1, 51):
            numeric_columns.append(
                "y{}".format(index)
            )

        self.validate_numeric_columns(
            numeric_columns
        )

        self.validate_unique_x_values()
        self.sort_by_x()


class TestDataLoader(BaseDataLoader):
    """
    Load and validate the test dataset.

    The test dataset must contain exactly two columns: x and y.
    """

    REQUIRED_COLUMNS = {
        "x",
        "y",
    }

    def validate_data(self) -> None:
        """
        Validate the test dataset.

        :raises InvalidDataFormatError:
            If the structure of the test data is invalid.
        """
        self.validate_common_structure()

        self.validate_required_columns(
            self.REQUIRED_COLUMNS
        )

        if self.data is None:
            raise InvalidDataFormatError(
                "Test data is not available."
            )

        unexpected_columns = (
            set(self.data.columns)
            - self.REQUIRED_COLUMNS
        )

        if unexpected_columns:
            raise InvalidDataFormatError(
                "The test dataset contains unexpected "
                "columns: {}".format(
                    ", ".join(
                        sorted(unexpected_columns)
                    )
                )
            )

        self.validate_numeric_columns(
            [
                "x",
                "y",
            ]
        )