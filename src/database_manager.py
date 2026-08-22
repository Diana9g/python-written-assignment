from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine

from src.exceptions import DatabaseOperationError


class DatabaseManager(object):
    """
    Manage the SQLite database.
    """

    def __init__(self, database_path):
        """
        Initialize the database manager.

        :param database_path: path to the SQLite database
        """
        self.database_path = Path(database_path)

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.engine = create_engine(
            "sqlite:///{}".format(self.database_path)
        )

    def save_data(self, data_frame, table_name):
        """
        Save a pandas DataFrame in the SQLite database.

        :param data_frame: pandas DataFrame to save
        :param table_name: name of the database table
        """
        try:
            data_frame.to_sql(
                table_name,
                self.engine,
                if_exists="replace",
                index=False
            )
        except Exception as error:
            raise DatabaseOperationError(
                "Data could not be saved: {}".format(error)
            ) from error

    def read_data(self, table_name):
        """
        Read a database table.

        :param table_name: name of the database table
        :return: database table as pandas DataFrame
        """
        try:
            data_frame = pd.read_sql_table(
                table_name,
                self.engine
            )
            return data_frame

        except Exception as error:
            raise DatabaseOperationError(
                "Data could not be read: {}".format(error)
            ) from error