
import csv
import sys


# *****************************************************************************
# *                               parser()                                    *
# *                                                                           *

def _parse_value(val: str):
    if val is None or val == "" or val.lower() == "nan":
        return None
    try:
        return float(val)
    except ValueError:
        return val


def parser(filepath):
    try:
        with open(filepath, mode='r') as f:
            reader = csv.DictReader(f)
            dataset = []
            for row in reader:
                cleaned_row = {}
                for key, val in row.items():
                    if key != "Index":
                        cleaned_row[key] = _parse_value(val)
                dataset.append(cleaned_row)
            return dataset
    except Exception as e:
        print(f"Erreur lors de la lecture du fichier : {e}", file=sys.stderr)
        sys.exit(1)
