"""
Unit tests for the FunctionAnalyzer class.

The tests verify the mathematical calculations used for ideal-function
selection and test-data mapping.
"""

import math
import unittest

import pandas as pd

from src.exceptions import (
    InvalidDataFormatError,
    MissingXValueError,
    TestMappingError,
)
from src.function_analyzer import FunctionAnalyzer


class TestFunctionAnalyzer(unittest.TestCase):
    """
    Test the FunctionAnalyzer class.
    """

    def setUp(self) -> None:
        """
        Create small controlled datasets before every test.
        """
        self.training_data = pd.DataFrame(
            {
                "x": [0.0, 1.0, 2.0],
                "y1": [1.0, 2.0, 3.0],
                "y2": [2.0, 4.0, 6.0],
            }
        )

        self.ideal_data = pd.DataFrame(
            {
                "x": [0.0, 1.0, 2.0],
                "y1": [1.0, 2.0, 3.0],
                "y2": [1.0, 3.0, 5.0],
                "y3": [2.0, 4.0, 6.0],
                "y4": [10.0, 10.0, 10.0],
            }
        )

        self.analyzer = FunctionAnalyzer(
            self.training_data,
            self.ideal_data
        )

    def test_sum_of_squared_deviations(self) -> None:
        """
        Test the least-squares calculation.

        Training values:
        1, 2, 3

        Ideal values:
        1, 3, 5

        Expected:
        (1 - 1)^2 + (2 - 3)^2 + (3 - 5)^2 = 5
        """
        result = (
            self.analyzer
            .calculate_sum_of_squared_deviations(
                self.training_data["y1"],
                self.ideal_data["y2"]
            )
        )

        self.assertAlmostEqual(
            result,
            5.0
        )

    def test_maximum_deviation(self) -> None:
        """
        Test calculation of the maximum absolute deviation.
        """
        result = (
            self.analyzer
            .calculate_maximum_deviation(
                self.training_data["y1"],
                self.ideal_data["y2"]
            )
        )

        self.assertAlmostEqual(
            result,
            2.0
        )

    def test_allowed_deviation(self) -> None:
        """
        Test the square-root-of-two mapping criterion.
        """
        maximum_deviation = 2.0

        result = (
            self.analyzer
            .calculate_allowed_deviation(
                maximum_deviation
            )
        )

        expected = (
            2.0 * math.sqrt(2)
        )

        self.assertAlmostEqual(
            result,
            expected
        )

    def test_select_correct_ideal_functions(self) -> None:
        """
        Test that the least-squares criterion selects
        the correct ideal functions.
        """
        selected = (
            self.analyzer
            .select_ideal_functions()
        )

        self.assertEqual(
            selected["y1"]["ideal_function"],
            "y1"
        )

        self.assertEqual(
            selected["y2"]["ideal_function"],
            "y3"
        )

    def test_exact_match_has_zero_least_square(self) -> None:
        """
        Test that identical functions have zero squared deviation.
        """
        selected = (
            self.analyzer
            .select_ideal_functions()
        )

        self.assertAlmostEqual(
            selected["y1"]["least_square"],
            0.0
        )

        self.assertAlmostEqual(
            selected["y2"]["least_square"],
            0.0
        )

    def test_exact_match_has_zero_maximum_deviation(self) -> None:
        """
        Test that identical training and ideal functions
        have zero maximum deviation.
        """
        selected = (
            self.analyzer
            .select_ideal_functions()
        )

        self.assertAlmostEqual(
            selected["y1"]["maximum_deviation"],
            0.0
        )

        self.assertAlmostEqual(
            selected["y2"]["maximum_deviation"],
            0.0
        )

    def test_selected_functions_dataframe(self) -> None:
        """
        Test conversion of selected functions to a DataFrame.
        """
        self.analyzer.select_ideal_functions()

        result = (
            self.analyzer
            .get_selected_functions_dataframe()
        )

        expected_columns = [
            "training_function",
            "ideal_function",
            "least_square",
            "maximum_deviation",
            "allowed_deviation",
        ]

        self.assertEqual(
            list(result.columns),
            expected_columns
        )

        self.assertEqual(
            len(result),
            2
        )

    def test_find_ideal_y(self) -> None:
        """
        Test retrieval of an ideal y-value for a given x-value.
        """
        result = self.analyzer.find_ideal_y(
            1.0,
            "y2"
        )

        self.assertAlmostEqual(
            result,
            3.0
        )

    def test_missing_x_value_raises_error(self) -> None:
        """
        Test that an unknown x-value raises MissingXValueError.
        """
        with self.assertRaises(
            MissingXValueError
        ):
            self.analyzer.find_ideal_y(
                100.0,
                "y1"
            )

    def test_different_x_values_raise_error(self) -> None:
        """
        Test that incompatible x-values are rejected.
        """
        invalid_ideal_data = (
            self.ideal_data.copy()
        )

        invalid_ideal_data["x"] = [
            0.0,
            1.0,
            3.0,
        ]

        with self.assertRaises(
            InvalidDataFormatError
        ):
            FunctionAnalyzer(
                self.training_data,
                invalid_ideal_data
            )

    def test_mapping_before_selection_raises_error(self) -> None:
        """
        Test that mapping cannot occur before ideal selection.
        """
        test_data = pd.DataFrame(
            {
                "x": [1.0],
                "y": [2.0],
            }
        )

        with self.assertRaises(
            TestMappingError
        ):
            self.analyzer.map_test_data(
                test_data
            )


if __name__ == "__main__":
    unittest.main()