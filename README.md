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


## Git Workflow

Development changes are created in separate feature branches based on
the `develop` branch.

After a feature is completed and tested, the changes are committed and
pushed to the remote repository. A Pull Request is then created against
the `develop` branch so that the changes can be reviewed before they are
merged.
