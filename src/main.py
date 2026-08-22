"""
Run the complete Programming with Python assignment application.

This module coordinates data loading, validation, database storage,
function analysis, test-data mapping, visualization, and logging.
"""

import logging

from src.config import DATABASE_FILE
from src.config import IDEAL_FUNCTIONS_FILE
from src.config import LOG_FILE
from src.config import TEST_FILE
from src.config import TRAINING_FILE
from src.config import VISUALIZATION_FILE
from src.config import create_project_directories

from src.data_loader import IdealDataLoader
from src.data_loader import TestDataLoader
from src.data_loader import TrainingDataLoader

from src.database_manager import DatabaseManager
from src.exceptions import AssignmentError
from src.function_analyzer import FunctionAnalyzer
from src.visualizer import FunctionVisualizer


def configure_logging() -> None:
    """
    Configure application logging.

    Log messages are written to the configured application log file.
    """
    logging.basicConfig(
        filename=LOG_FILE,
        filemode="w",
        level=logging.INFO,
        format=(
            "%(asctime)s - "
            "%(levelname)s - "
            "%(name)s - "
            "%(message)s"
        )
    )


def main():
    """
    Run the complete data analysis program.

    The program loads and validates the input datasets, stores the
    training and ideal-function data in a SQLite database, selects
    the best ideal functions, maps valid test points, stores the
    calculated results, creates an interactive visualization, and
    records execution information in a log file.
    """
    create_project_directories()
    configure_logging()

    logging.info(
        "Application started."
    )

    try:
        print("Loading training data...")
        training_loader = TrainingDataLoader(
            TRAINING_FILE
        )

        training_data = (
            training_loader.load_data()
        )

        logging.info(
            "Training data loaded successfully."
        )

        print("Loading ideal functions...")
        ideal_loader = IdealDataLoader(
            IDEAL_FUNCTIONS_FILE
        )

        ideal_data = (
            ideal_loader.load_data()
        )

        logging.info(
            "Ideal-function data loaded successfully."
        )

        print("Loading test data...")
        test_loader = TestDataLoader(
            TEST_FILE
        )

        test_data = (
            test_loader.load_data()
        )

        logging.info(
            "Test data loaded successfully."
        )

        print("Creating database...")
        database_manager = DatabaseManager(
            DATABASE_FILE
        )

        logging.info(
            "Database initialized at %s.",
            DATABASE_FILE
        )

        print("Saving training data...")
        database_manager.save_data(
            training_data,
            "training_data"
        )

        print("Saving ideal functions...")
        database_manager.save_data(
            ideal_data,
            "ideal_functions"
        )

        print("Selecting ideal functions...")
        function_analyzer = FunctionAnalyzer(
            training_data,
            ideal_data
        )

        selected_functions = (
            function_analyzer
            .select_ideal_functions()
        )

        for training_function, values in (
            selected_functions.items()
        ):
            logging.info(
                (
                    "Training function %s matched with "
                    "ideal function %s. "
                    "Least square: %.6f, "
                    "maximum deviation: %.6f, "
                    "allowed deviation: %.6f."
                ),
                training_function,
                values["ideal_function"],
                values["least_square"],
                values["maximum_deviation"],
                values["allowed_deviation"]
            )

        selected_functions_data = (
            function_analyzer
            .get_selected_functions_dataframe()
        )

        print("Saving selected functions...")
        database_manager.save_data(
            selected_functions_data,
            "selected_functions"
        )

        print("Mapping test data...")
        mapped_test_data = (
            function_analyzer.map_test_data(
                test_data
            )
        )

        mapped_count = len(
            mapped_test_data
        )

        unmapped_count = (
            len(test_data)
            - mapped_count
        )

        logging.info(
            "%s test points were successfully mapped.",
            mapped_count
        )

        logging.info(
            "%s test points could not be mapped.",
            unmapped_count
        )

        print("Saving mapped test data...")
        database_manager.save_data(
            mapped_test_data,
            "test_results"
        )

        print("Creating visualization...")
        visualizer = FunctionVisualizer(
            VISUALIZATION_FILE
        )

        visualizer.create_visualization(
            training_data,
            ideal_data,
            test_data,
            selected_functions,
            mapped_test_data
        )

        logging.info(
            "Visualization saved to %s.",
            VISUALIZATION_FILE
        )

        print()
        print("Selected ideal functions:")
        print(selected_functions)

        print()
        print(
            "Number of mapped test points: {}".format(
                mapped_count
            )
        )

        print(
            "Number of unmapped test points: {}".format(
                unmapped_count
            )
        )

        print()
        print("Mapped test data:")
        print(mapped_test_data)

        print()
        print(
            "Visualization saved to: {}".format(
                VISUALIZATION_FILE
            )
        )

        logging.info(
            "Application completed successfully."
        )

        print()
        print("Program completed successfully.")

    except AssignmentError as error:
        logging.exception(
            "Application error occurred."
        )

        print(
            "Application error: {}".format(
                error
            )
        )

    except FileNotFoundError as error:
        logging.exception(
            "Input file could not be found."
        )

        print(
            "File error: {}".format(
                error
            )
        )

    except Exception as error:
        logging.exception(
            "Unexpected application error."
        )

        print(
            "Unexpected error: {}".format(
                error
            )
        )


if __name__ == "__main__":
    main()