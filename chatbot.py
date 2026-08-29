import datetime
from typing import Optional, Dict, List

GENERIC_REMINDER = (
    "Note: This system is for educational use only and does not give a medical diagnosis. "
    "Please consult a qualified doctor or cardiologist for professional medical advice."
)

def generate_chatbot_response(user_message: str, latest_context: Optional[Dict] = None) -> str:
    msg = (user_message or "").lower()

    parts = []  # type: List[str]

    if latest_context:
        risk_label = latest_context.get("risk_label")
        prob = latest_context.get("risk_probability")
        if risk_label and prob is not None:
            parts.append(
                "Your latest stroke risk level was **%s** with a probability of about %.1f%% (as of %s)."
                % (risk_label.upper(), float(prob) * 100.0, datetime.datetime.now().strftime("%Y-%m-%d"))
            )

        hr = latest_context.get("heart_rate")
        if hr:
            parts.append("Recent heart rate: %s bpm." % hr)

        systolic = latest_context.get("systolic_bp")
        diastolic = latest_context.get("diastolic_bp")
        if systolic and diastolic:
            parts.append("Recent blood pressure: %s/%s mmHg." % (systolic, diastolic))

        spo2 = latest_context.get("spo2")
        if spo2:
            parts.append("Recent SpO₂: %s%%." % spo2)

    if "exercise" in msg or "walk" in msg:
        parts.append(
            "Regular moderate exercise like brisk walking for about 30 minutes a day, "
            "5 days a week, can help reduce your stroke risk."
        )
    elif "diet" in msg or "food" in msg or "eat" in msg:
        parts.append(
            "Try to follow a heart-healthy diet: more fruits, vegetables, whole grains, and less salt, sugar, and fried foods."
        )
    elif "smoke" in msg or "smoking" in msg:
        parts.append(
            "Smoking is a major risk factor for stroke. Reducing and quitting smoking can greatly improve your heart health."
        )
    elif "bp" in msg or "blood pressure" in msg:
        parts.append(
            "Keeping your blood pressure under control with a low-salt diet, stress management, and regular check-ups is very important."
        )
    elif "hi" in msg or "hello" in msg:
        parts.append(
            "Hello! I am your heart health assistant. Ask me about lifestyle, diet, exercise, smoking, or stroke prevention tips."
        )
    else:
        parts.append(
            "You can ask me how to reduce your stroke risk through exercise, diet, quitting smoking, or managing blood pressure."
        )

    parts.append(GENERIC_REMINDER)
    return "\n\n".join(parts)
