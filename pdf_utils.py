from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from datetime import datetime
import os
from typing import List, Dict

def generate_report_pdf(output_path: str, patient_name: str, email: str, predictions: List[Dict]) -> str:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    c = canvas.Canvas(output_path, pagesize=A4)
    width, height = A4

    y = height - 50
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, y, "Heart Stroke Risk Report")
    y -= 30

    c.setFont("Helvetica", 11)
    c.drawString(50, y, "Patient Name: %s" % (patient_name or "N/A"))
    y -= 15
    c.drawString(50, y, "Email: %s" % (email or "N/A"))
    y -= 15
    c.drawString(50, y, "Generated on: %s" % datetime.now().strftime("%Y-%m-%d %H:%M"))
    y -= 25

    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Recent Predictions:")
    y -= 20
    c.setFont("Helvetica", 10)

    for row in predictions[:10]:
        prob = float(row.get("risk_probability", 0.0))
        line = "%s | Risk: %s (%.1f%%) | BP: %s/%s | HR: %s | SpO2: %s%%" % (
            row.get("created_at", ""),
            row.get("risk_label", ""),
            prob * 100.0,
            row.get("systolic_bp", ""),
            row.get("diastolic_bp", ""),
            row.get("heart_rate", ""),
            row.get("spo2", ""),
        )
        if y < 80:
            c.showPage()
            y = height - 50
            c.setFont("Helvetica", 10)
        c.drawString(50, y, line)
        y -= 15

    c.showPage()
    c.save()
    return output_path
