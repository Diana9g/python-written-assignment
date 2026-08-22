"""
Create interactive visualizations for the analysis results.

This module uses Bokeh to visualize the complete test dataset,
the training functions, their selected ideal functions, mapped
test data, and the allowed deviation ranges used for test-point
assignment.
"""

from pathlib import Path

import pandas as pd

from bokeh.layouts import column
from bokeh.models import Band
from bokeh.models import ColumnDataSource
from bokeh.plotting import figure
from bokeh.plotting import output_file
from bokeh.plotting import save

from src.exceptions import VisualizationError


class FunctionVisualizer(object):
    """
    Create Bokeh visualizations for the complete test dataset,
    selected ideal functions, and mapped test data.
    """

    def __init__(self, output_path: Path) -> None:
        """
        Initialize the visualizer.

        :param output_path:
            Path of the HTML file that will contain the plots.
        """
        self.output_path = Path(output_path)

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

    def create_visualization(
            self,
            training_data: pd.DataFrame,
            ideal_data: pd.DataFrame,
            test_data: pd.DataFrame,
            selected_functions: dict,
            mapped_test_data: pd.DataFrame) -> None:
        """
        Create and save the complete Bokeh visualization.

        The visualization contains:
        - one overview plot with all original test data;
        - one plot for every selected training function.

        Each training-function plot contains:
        - the training function;
        - the selected ideal function;
        - the allowed deviation range;
        - mapped test points assigned to that ideal function.

        :param training_data:
            Training dataset.
        :param ideal_data:
            Ideal-functions dataset.
        :param test_data:
            Complete original test dataset.
        :param selected_functions:
            Dictionary containing the selected ideal functions.
        :param mapped_test_data:
            DataFrame containing mapped test points.
        :raises VisualizationError:
            If the visualization cannot be generated.
        """
        try:
            if not selected_functions:
                raise VisualizationError(
                    "No selected functions are available "
                    "for visualization."
                )

            plots = []

            test_data_plot = (
                self._create_test_data_plot(
                    test_data
                )
            )

            plots.append(
                test_data_plot
            )

            for (
                training_function,
                function_information
            ) in selected_functions.items():

                ideal_function = (
                    function_information[
                        "ideal_function"
                    ]
                )

                allowed_deviation = (
                    function_information[
                        "allowed_deviation"
                    ]
                )

                plot = self._create_function_plot(
                    training_data,
                    ideal_data,
                    mapped_test_data,
                    training_function,
                    ideal_function,
                    allowed_deviation
                )

                plots.append(
                    plot
                )

            output_file(
                self.output_path,
                title="Function Analysis Results"
            )

            save(
                column(*plots)
            )

        except VisualizationError:
            raise

        except Exception as error:
            raise VisualizationError(
                "The visualization could not be "
                "generated: {}".format(
                    error
                )
            ) from error

    def _create_test_data_plot(
            self,
            test_data: pd.DataFrame):
        """
        Create an overview plot containing all original test data.

        :param test_data:
            Complete test dataset.
        :return:
            Configured Bokeh figure.
        """
        plot = figure(
            title="Complete Test Dataset",
            x_axis_label="x",
            y_axis_label="y",
            width=900,
            height=450,
            tools=(
                "pan,wheel_zoom,box_zoom,"
                "reset,save"
            )
        )

        test_source = ColumnDataSource(
            data={
                "x": test_data["x"],
                "y": test_data["y"],
            }
        )

        plot.scatter(
            x="x",
            y="y",
            source=test_source,
            size=7,
            marker="circle",
            legend_label="All test data"
        )

        plot.legend.location = "top_left"
        plot.legend.click_policy = "hide"

        return plot

    def _create_function_plot(
            self,
            training_data: pd.DataFrame,
            ideal_data: pd.DataFrame,
            mapped_test_data: pd.DataFrame,
            training_function: str,
            ideal_function: str,
            allowed_deviation: float):
        """
        Create one plot for a training/ideal function pair.

        :param training_data:
            Training dataset.
        :param ideal_data:
            Ideal-functions dataset.
        :param mapped_test_data:
            Mapped test dataset.
        :param training_function:
            Name of the training function.
        :param ideal_function:
            Name of the selected ideal function.
        :param allowed_deviation:
            Maximum allowed y-deviation for mapped test points.
        :return:
            Configured Bokeh figure.
        """
        plot = figure(
            title=(
                "Training {} and Ideal {}".format(
                    training_function,
                    ideal_function
                )
            ),
            x_axis_label="x",
            y_axis_label="y",
            width=900,
            height=450,
            tools=(
                "pan,wheel_zoom,box_zoom,"
                "reset,save"
            )
        )

        training_source = ColumnDataSource(
            data={
                "x": training_data["x"],
                "y": training_data[
                    training_function
                ],
            }
        )

        ideal_values = ideal_data[
            ideal_function
        ]

        ideal_source = ColumnDataSource(
            data={
                "x": ideal_data["x"],
                "y": ideal_values,
            }
        )

        deviation_source = ColumnDataSource(
            data={
                "x": ideal_data["x"],
                "lower": (
                    ideal_values
                    - allowed_deviation
                ),
                "upper": (
                    ideal_values
                    + allowed_deviation
                ),
            }
        )

        mapped_points = mapped_test_data[
            mapped_test_data[
                "ideal_function"
            ] == ideal_function
        ]

        mapped_source = ColumnDataSource(
            data={
                "x": mapped_points["x"],
                "y": mapped_points["y"],
            }
        )

        plot.line(
            x="x",
            y="y",
            source=training_source,
            line_width=2,
            legend_label=(
                "Training {}".format(
                    training_function
                )
            )
        )

        plot.line(
            x="x",
            y="y",
            source=ideal_source,
            line_width=2,
            line_dash="dashed",
            legend_label=(
                "Ideal {}".format(
                    ideal_function
                )
            )
        )

        deviation_band = Band(
            base="x",
            lower="lower",
            upper="upper",
            source=deviation_source,
            level="underlay",
            fill_alpha=0.15
        )

        plot.add_layout(
            deviation_band
        )

        plot.scatter(
            x="x",
            y="y",
            source=mapped_source,
            size=8,
            marker="circle",
            legend_label="Mapped test data"
        )

        plot.legend.location = "top_left"
        plot.legend.click_policy = "hide"

        return plot