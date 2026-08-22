"""
Analyze training functions, select ideal functions, and map test data.

This module compares four training functions with fifty ideal
functions using the least-squares criterion. It also maps test
points to the selected ideal functions according to the maximum
allowed deviation defined by the assignment.
"""

import math

import numpy as np
import pandas as pd

from src.exceptions import (
    FunctionSelectionError,
    InvalidDataFormatError,
    MissingXValueError,
    TestMappingError,
)


class FunctionAnalyzer(object):
    """
    Select ideal functions and map test points.

    The analyzer compares each training function with all available
    ideal functions. The ideal function with the smallest sum of
    squared y-deviations is selected.

    Test points are subsequently assigned to the selected ideal
    functions if their deviation does not exceed the maximum
    training deviation multiplied by the square root of two.
    """

    def __init__(self, training_data, ideal_data):
        """
        Initialize the function analyzer.

        :param training_data: training data as pandas DataFrame
        :param ideal_data: ideal functions as pandas DataFrame
        """
        self.training_data = training_data
        self.ideal_data = ideal_data
        self.selected_functions = {}

        self.validate_x_values()

    def validate_x_values(self):
        """
        Check whether training and ideal datasets use matching x-values.

        The comparison uses numpy.allclose() because x-values are
        floating-point numbers and exact equality can be unreliable.

        :raises InvalidDataFormatError:
            if the datasets have different lengths or x-values
        """
        training_x = self.training_data["x"].to_numpy()
        ideal_x = self.ideal_data["x"].to_numpy()

        if len(training_x) != len(ideal_x):
            raise InvalidDataFormatError(
                "Training and ideal datasets contain different "
                "numbers of x-values."
            )

        if not np.allclose(
            training_x,
            ideal_x
        ):
            raise InvalidDataFormatError(
                "Training and ideal datasets must contain "
                "identical x-values."
            )

    @staticmethod
    def calculate_sum_of_squared_deviations(
            training_values,
            ideal_values):
        """
        Calculate the sum of squared y-deviations.

        :param training_values:
            y-values of one training function
        :param ideal_values:
            y-values of one ideal function
        :return:
            sum of squared deviations
        """
        deviations = (
            training_values.to_numpy()
            - ideal_values.to_numpy()
        )

        squared_deviations = deviations ** 2

        return float(
            np.sum(squared_deviations)
        )

    @staticmethod
    def calculate_maximum_deviation(
            training_values,
            ideal_values):
        """
        Calculate the maximum absolute y-deviation.

        :param training_values:
            y-values of one training function
        :param ideal_values:
            y-values of the selected ideal function
        :return:
            maximum absolute deviation
        """
        deviations = np.abs(
            training_values.to_numpy()
            - ideal_values.to_numpy()
        )

        return float(
            np.max(deviations)
        )

    @staticmethod
    def calculate_allowed_deviation(
            maximum_deviation):
        """
        Calculate the maximum allowed deviation for test data.

        According to the assignment, the maximum deviation of a
        test point may not exceed the maximum deviation between
        the training function and its selected ideal function by
        more than the factor square root of two.

        :param maximum_deviation:
            maximum training-to-ideal deviation
        :return:
            allowed deviation for test-point mapping
        """
        return float(
            maximum_deviation * math.sqrt(2)
        )

    def select_ideal_functions(self):
        """
        Select the best ideal function for every training function.

        The selection criterion is the minimum sum of squared
        y-deviations.

        :return:
            dictionary containing information about the selected
            ideal functions
        :raises FunctionSelectionError:
            if ideal functions cannot be selected
        """
        try:
            training_columns = [
                column
                for column in self.training_data.columns
                if column != "x"
            ]

            ideal_columns = [
                column
                for column in self.ideal_data.columns
                if column != "x"
            ]

            for training_column in training_columns:
                smallest_deviation = float("inf")
                selected_ideal_column = None

                for ideal_column in ideal_columns:
                    least_square = (
                        self.calculate_sum_of_squared_deviations(
                            self.training_data[
                                training_column
                            ],
                            self.ideal_data[
                                ideal_column
                            ]
                        )
                    )

                    if least_square < smallest_deviation:
                        smallest_deviation = least_square
                        selected_ideal_column = ideal_column

                if selected_ideal_column is None:
                    raise FunctionSelectionError(
                        "No ideal function could be selected "
                        "for training function '{}'.".format(
                            training_column
                        )
                    )

                maximum_deviation = (
                    self.calculate_maximum_deviation(
                        self.training_data[
                            training_column
                        ],
                        self.ideal_data[
                            selected_ideal_column
                        ]
                    )
                )

                allowed_deviation = (
                    self.calculate_allowed_deviation(
                        maximum_deviation
                    )
                )

                self.selected_functions[
                    training_column
                ] = {
                    "ideal_function": (
                        selected_ideal_column
                    ),
                    "least_square": (
                        smallest_deviation
                    ),
                    "maximum_deviation": (
                        maximum_deviation
                    ),
                    "allowed_deviation": (
                        allowed_deviation
                    ),
                }

            return self.selected_functions

        except FunctionSelectionError:
            raise

        except Exception as error:
            raise FunctionSelectionError(
                "Ideal functions could not be selected: {}".format(
                    error
                )
            ) from error

    def find_ideal_y(
            self,
            test_x,
            ideal_function):
        """
        Find the y-value of an ideal function for a test x-value.

        numpy.isclose() is used because the x-values are
        floating-point numbers.

        :param test_x:
            x-value of the test point
        :param ideal_function:
            name of the selected ideal function
        :return:
            corresponding ideal y-value
        :raises MissingXValueError:
            if the x-value does not exist in the ideal dataset
        """
        matching_rows = self.ideal_data[
            np.isclose(
                self.ideal_data["x"].to_numpy(),
                test_x
            )
        ]

        if matching_rows.empty:
            raise MissingXValueError(
                "The x-value {} is missing from "
                "the ideal dataset.".format(
                    test_x
                )
            )

        return float(
            matching_rows[
                ideal_function
            ].iloc[0]
        )

    def map_test_data(self, test_data):
        """
        Map test points to the selected ideal functions.

        A test point is assigned only when its absolute y-deviation
        is less than or equal to the allowed deviation of a selected
        ideal function.

        If more than one selected ideal function satisfies the
        criterion, the function with the smallest deviation is used.

        :param test_data:
            test data as pandas DataFrame
        :return:
            mapped test data as pandas DataFrame
        :raises TestMappingError:
            if the mapping process cannot be completed
        """
        if not self.selected_functions:
            raise TestMappingError(
                "The ideal functions must be selected "
                "before test data can be mapped."
            )

        mapped_values = []

        try:
            for _, row in test_data.iterrows():
                test_x = float(
                    row["x"]
                )

                test_y = float(
                    row["y"]
                )

                smallest_deviation = float("inf")
                selected_ideal_function = None

                for values in (
                    self.selected_functions.values()
                ):
                    ideal_function = (
                        values["ideal_function"]
                    )

                    ideal_y = self.find_ideal_y(
                        test_x,
                        ideal_function
                    )

                    deviation = abs(
                        test_y - ideal_y
                    )

                    allowed_deviation = (
                        values["allowed_deviation"]
                    )

                    if (
                        deviation <= allowed_deviation
                        and deviation < smallest_deviation
                    ):
                        smallest_deviation = deviation
                        selected_ideal_function = (
                            ideal_function
                        )

                if selected_ideal_function is not None:
                    mapped_values.append(
                        {
                            "x": test_x,
                            "y": test_y,
                            "delta_y": (
                                smallest_deviation
                            ),
                            "ideal_function": (
                                selected_ideal_function
                            ),
                        }
                    )

            mapped_data = pd.DataFrame(
                mapped_values,
                columns=[
                    "x",
                    "y",
                    "delta_y",
                    "ideal_function",
                ]
            )

            return mapped_data

        except MissingXValueError:
            raise

        except TestMappingError:
            raise

        except Exception as error:
            raise TestMappingError(
                "Test data could not be mapped: {}".format(
                    error
                )
            ) from error
            
            
    def get_selected_functions_dataframe(self) -> pd.DataFrame:
        """
        Convert the selected-function results into a DataFrame.

        :return: DataFrame containing the selected ideal functions
            and their calculated deviation values.
        """
        if not self.selected_functions:
            raise FunctionSelectionError(
                "No selected functions are available."
            )

        rows = []

        for training_function, values in (
            self.selected_functions.items()
        ):
            rows.append(
                {
                    "training_function": training_function,
                    "ideal_function": values["ideal_function"],
                    "least_square": values["least_square"],
                    "maximum_deviation": (
                        values["maximum_deviation"]
                    ),
                    "allowed_deviation": (
                        values["allowed_deviation"]
                    ),
                }
            )

        return pd.DataFrame(rows)