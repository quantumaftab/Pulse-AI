# utils.py

def get_severity(spo2, hr, temp):
    """
    Returns severity as lowercase string: 'high', 'medium', or 'low'.
    Based on strict clinical thresholds.
    """
    # Critical conditions
    if spo2 < 90 or hr > 130 or temp > 39.0:
        return "high"
    if hr < 50 or temp < 35.0:
        return "high"
    # Moderate conditions
    if spo2 < 94 or hr > 100 or temp > 38.5:
        return "medium"
    return "low"

def get_recommendation(severity):
    """
    severity: 'high', 'medium', or 'low' (case-insensitive)
    """
    s = severity.lower()
    if s == "high":
        return "Immediate Emergency Care"
    elif s == "medium":
        return "Consult Doctor Soon"
    else:
        return "Home Care"