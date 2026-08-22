"""
Store configuration values and project paths.

This module defines the locations of the input files, database,
log file, and generated output files.
"""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIRECTORY = PROJECT_ROOT / "data"
DATABASE_DIRECTORY = PROJECT_ROOT / "database"
LOG_DIRECTORY = PROJECT_ROOT / "logs"
OUTPUT_DIRECTORY = PROJECT_ROOT / "output"

TRAINING_FILE = DATA_DIRECTORY / "train.csv"
IDEAL_FUNCTIONS_FILE = DATA_DIRECTORY / "ideal.csv"
TEST_FILE = DATA_DIRECTORY / "test.csv"

DATABASE_FILE = DATABASE_DIRECTORY / "assignment_results.db"
LOG_FILE = LOG_DIRECTORY / "application.log"
VISUALIZATION_FILE = OUTPUT_DIRECTORY / "function_analysis.html"


def create_project_directories() -> None:
    """
    Create directories used for generated project files.

    The method creates database, log, and output directories
    if they do not already exist.
    """
    directories = [
        DATABASE_DIRECTORY,
        LOG_DIRECTORY,
        OUTPUT_DIRECTORY,
    ]

    for directory in directories:
        directory.mkdir(
            parents=True,
            exist_ok=True
        )