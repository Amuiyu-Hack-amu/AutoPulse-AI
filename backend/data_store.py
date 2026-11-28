
import json
import os
from datetime import datetime

DATA_FILE = os.path.join(
    os.path.dirname(__file__),
    "vehicle_data.json"
)


def save_vehicle_event(event):

    data = []

    if os.path.exists(DATA_FILE):
        try:
            with open(DATA_FILE, "r") as file:
                data = json.load(file)
        except (json.JSONDecodeError, OSError):
            data = []

    event = event.copy()
    event["received_at"] = datetime.now().isoformat()

    data.append(event)

    # Keep latest 500 vehicle records
    data = data[-500:]

    temp_file = DATA_FILE + ".tmp"

    with open(temp_file, "w") as file:
        json.dump(data, file, indent=4)

    os.replace(temp_file, DATA_FILE)


def get_vehicle_data():

    if not os.path.exists(DATA_FILE):
        return []

    try:
        with open(DATA_FILE, "r") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        return []
