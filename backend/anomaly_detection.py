
"""
AutoPulse AI - Vehicle Anomaly Detection & Health Engine
Team: CodeVelocity
"""

def detect_anomalies(event):
    """Detect abnormal vehicle sensor readings."""

    alerts = []

    temperature = float(event.get("engine_temperature", 0))
    vibration = float(event.get("vibration", 0))
    rpm = float(event.get("rpm", 0))
    battery = float(event.get("battery_voltage", 0))
    fuel = float(event.get("fuel_level", 0))

    # 1. Engine Temperature
    if temperature >= 110:
        alerts.append({
            "sensor": "Engine Temperature",
            "value": temperature,
            "severity": "CRITICAL",
            "message": "Engine overheating detected!"
        })
    elif temperature >= 100:
        alerts.append({
            "sensor": "Engine Temperature",
            "value": temperature,
            "severity": "WARNING",
            "message": "Engine temperature is high."
        })

    # 2. Vehicle Vibration
    if vibration >= 8:
        alerts.append({
            "sensor": "Vibration",
            "value": vibration,
            "severity": "CRITICAL",
            "message": "Abnormal vehicle vibration detected!"
        })
    elif vibration >= 6:
        alerts.append({
            "sensor": "Vibration",
            "value": vibration,
            "severity": "WARNING",
            "message": "Unusual vibration detected."
        })

    # 3. Engine RPM
    if rpm >= 5000:
        alerts.append({
            "sensor": "RPM",
            "value": rpm,
            "severity": "WARNING",
            "message": "Unusually high engine RPM."
        })

    # 4. Battery Voltage
    if battery < 12:
        alerts.append({
            "sensor": "Battery Voltage",
            "value": battery,
            "severity": "CRITICAL",
            "message": "Low battery voltage detected!"
        })

    # 5. Fuel Level
    if fuel < 15:
        alerts.append({
            "sensor": "Fuel Level",
            "value": fuel,
            "severity": "WARNING",
            "message": "Fuel level is critically low."
        })

    return alerts


def calculate_health_score(alerts):
    """
    Calculate vehicle health score out of 100.

    CRITICAL alert = -30 points
    WARNING alert = -15 points
    """

    score = 100

    for alert in alerts:

        if alert["severity"] == "CRITICAL":
            score -= 30

        elif alert["severity"] == "WARNING":
            score -= 15

    return max(0, min(100, score))


def get_vehicle_status(score, alerts):
    """Determine the overall vehicle condition."""

    if any(alert["severity"] == "CRITICAL" for alert in alerts):
        return "CRITICAL"

    elif score < 80:
        return "NEEDS ATTENTION"

    return "HEALTHY"


def get_recommendations(alerts):
    """Generate maintenance recommendations."""

    recommendations = []

    recommendation_map = {
        "Engine Temperature":
            "Inspect the cooling system, radiator and coolant level.",

        "Vibration":
            "Inspect engine mounts, tyres and suspension components.",

        "RPM":
            "Check engine performance and avoid excessive acceleration.",

        "Battery Voltage":
            "Inspect the battery, alternator and electrical connections.",

        "Fuel Level":
            "Refuel the vehicle as soon as possible."
    }

    for alert in alerts:

        recommendation = recommendation_map.get(alert["sensor"])

        if recommendation and recommendation not in recommendations:
            recommendations.append(recommendation)

    if not recommendations:
        recommendations.append(
            "Vehicle is operating normally. Continue routine maintenance."
        )

    return recommendations


def analyze_vehicle(event):
    """
    Complete AutoPulse AI vehicle analysis.
    """

    alerts = detect_anomalies(event)

    health_score = calculate_health_score(alerts)

    vehicle_status = get_vehicle_status(
        health_score, alerts
    )

    recommendations = get_recommendations(alerts)

    result = {
        "vehicle_id": event.get("vehicle_id", "Unknown"),
        "health_score": health_score,
        "status": vehicle_status,
        "total_alerts": len(alerts),
        "alerts": alerts,
        "recommendations": recommendations
    }

    # Display AI Analysis
    print("\n========== AUTOPULSE AI ANALYSIS ==========")

    print("Vehicle ID:", result["vehicle_id"])

    print("Health Score:", str(health_score) + "/100")

    print("Vehicle Status:", vehicle_status)

    print("\n--- ANOMALY ALERTS ---")

    if alerts:
        for alert in alerts:
            print(
                f"[{alert['severity']}] "
                f"{alert['sensor']}: {alert['message']}"
            )
    else:
        print("No abnormalities detected.")

    print("\n--- MAINTENANCE RECOMMENDATIONS ---")

    for index, recommendation in enumerate(
        recommendations, start=1
    ):
        print(f"{index}. {recommendation}")

    print("\nTotal Alerts:", len(alerts))

    print("===========================================\n")

    return result
