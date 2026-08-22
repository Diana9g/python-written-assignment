"""
Define custom exceptions for the application.

The exceptions in this module provide clear error categories
for data loading, validation, database operations, and mapping.
"""


class AssignmentError(Exception):
    """
    Base exception for errors raised by the application.
    """


class DataLoadingError(AssignmentError):
    """
    Raised when an input dataset cannot be loaded.
    """


class InvalidDataFormatError(AssignmentError):
    """
    Raised when an input dataset has an invalid structure.
    """


class MissingColumnError(InvalidDataFormatError):
    """
    Raised when a required dataset column is missing.
    """


class MissingXValueError(AssignmentError):
    """
    Raised when an x-value cannot be found in the ideal dataset.
    """


class DatabaseOperationError(AssignmentError):
    """
    Raised when a database operation cannot be completed.
    """


class VisualizationError(AssignmentError):
    """
    Raised when a visualization cannot be generated or saved.
    """
  
  
class FunctionSelectionError(AssignmentError):
    """
    Raised when ideal functions cannot be selected.
    """


class TestMappingError(AssignmentError):
    """
    Raised when test data cannot be mapped.
    """