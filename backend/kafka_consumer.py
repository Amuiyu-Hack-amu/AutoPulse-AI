
import os
import json
import logging

from dotenv import load_dotenv
from confluent_kafka import Consumer, KafkaException

from anomaly_detection import analyze_vehicle
from data_store import save_vehicle_event
from prediction_model import predict_vehicle_risk


# Load environment variables
load_dotenv()

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# Kafka configuration
config = {
    "bootstrap.servers": os.getenv("KAFKA_BOOTSTRAP_SERVERS"),
    "security.protocol": os.getenv("KAFKA_SECURITY_PROTOCOL"),
    "sasl.mechanism": os.getenv("KAFKA_SASL_MECHANISM"),
    "sasl.username": os.getenv("KAFKA_SASL_USERNAME"),
    "sasl.password": os.getenv("KAFKA_SASL_PASSWORD"),

    # New consumer group
    "group.id": "codevelocity_autopulse_prediction_v2",

    # Read previous messages for this new group
    "auto.offset.reset": "earliest",
    "enable.auto.commit": True
}

TOPIC = os.getenv(
    "KAFKA_TOPIC",
    "codevelocity_vehicle_events"
)


def validate_config():

    required = [
        "bootstrap.servers",
        "security.protocol",
        "sasl.mechanism",
        "sasl.username",
        "sasl.password"
    ]

    missing = [
        key for key in required
        if not config.get(key)
    ]

    if missing:
        raise ValueError(
            "Missing Kafka configuration: " + ", ".join(missing)
        )


# Display vehicle sensor data
def process_vehicle_event(event):

    print("\n========== AUTOPULSE AI ==========")

    print("Vehicle ID:", event.get("vehicle_id"))
    print("Engine Temperature:", event.get("engine_temperature"))
    print("Vibration:", event.get("vibration"))
    print("RPM:", event.get("rpm"))
    print("Battery Voltage:", event.get("battery_voltage"))
    print("Speed:", event.get("speed"))
    print("Fuel Level:", event.get("fuel_level"))

    print("=================================\n")


# AI anomaly detection
def run_anomaly_detection(event):

    logging.info("Running AI anomaly detection...")

    try:
        analyze_vehicle(event)

    except Exception:
        logging.exception("AI anomaly detection failed")


# AI predictive maintenance
def run_ai_prediction(event):

    logging.info("Running AI predictive maintenance...")

    try:

        result = predict_vehicle_risk(event)

        if not isinstance(result, dict):
            logging.error(
                "Invalid prediction result: %s",
                result
            )
            return

        print("\n========== AI RISK PREDICTION ==========")

        for key, value in result.items():
            print(
                f"{key.replace('_', ' ').title()}: {value}"
            )

        print("========================================\n")

        logging.info(
            "AI prediction completed for %s",
            event.get("vehicle_id")
        )

    except Exception:
        logging.exception("AI prediction failed")


# Process incoming Kafka message
def process_message(msg):

    try:

        if msg.value() is None:
            logging.warning("Received empty Kafka message")
            return

        payload = msg.value().decode("utf-8")
        event = json.loads(payload)

        if not isinstance(event, dict):
            logging.error("Invalid vehicle event format")
            return

        if not event.get("vehicle_id"):
            logging.error("Vehicle ID missing from event")
            return

        logging.info(
            "Received vehicle event: %s | Partition: %s | Offset: %s",
            event.get("vehicle_id"),
            msg.partition(),
            msg.offset()
        )

        # Save vehicle data
        save_vehicle_event(event)

        logging.info(
            "Vehicle data saved successfully: %s",
            event.get("vehicle_id")
        )

        # Display sensor information
        process_vehicle_event(event)

        # Run anomaly detection
        run_anomaly_detection(event)

        # Run predictive maintenance
        run_ai_prediction(event)

    except (UnicodeDecodeError, json.JSONDecodeError):
        logging.exception("Invalid Kafka message")

    except Exception:
        logging.exception("Error processing vehicle event")


# Main Kafka consumer
def start_consumer():

    validate_config()

    consumer = Consumer(config)

    try:

        consumer.subscribe([TOPIC])

        logging.info("Connected to Kafka successfully")
        logging.info("Consumer Group: %s", config["group.id"])
        logging.info("Listening to topic: %s", TOPIC)

        while True:

            msg = consumer.poll(1.0)

            if msg is None:
                continue

            if msg.error():
                logging.error("Kafka error: %s", msg.error())
                continue

            process_message(msg)

    except KeyboardInterrupt:

        logging.info("Consumer stopped by user")

    except (KafkaException, ValueError):

        logging.exception("Kafka consumer error")

    finally:

        consumer.close()

        logging.info("Kafka consumer closed")


if __name__ == "__main__":
    start_consumer()
