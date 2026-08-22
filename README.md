# Programming with Python Written Assignment

This project implements an object-oriented Python application for
selecting four ideal functions from a set of fifty candidate
functions and mapping test data according to a defined deviation
criterion.

## Project Structure

- `data/` - input CSV files
- `database/` - generated SQLite database
- `logs/` - application log files
- `output/` - generated Bokeh visualization
- `src/` - application source code
- `tests/` - unit and integration tests

## Requirements

Python 3.10 or newer is recommended.

External libraries:

- pandas
- numpy
- SQLAlchemy
- bokeh

Install the required packages with:

```bash
python -m pip install -r requirements.txt