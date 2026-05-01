import json
from pathlib import Path


def read_json(file_name):
    project_directory = Path(__file__).parent.absolute()
    print(project_directory)
    with open(f"/Users/vkaladhar/PycharmProjects/PythonProject4/{file_name}", "r") as f:
        return json.load(f)