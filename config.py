import os

# --------------------------
# MySQL Database Configuration
# --------------------------
DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "",
    "database": "heart_stroke_db",
    "port": 3306,
}

# --------------------------
# Email Configuration
# --------------------------
SENDER_EMAIL = "customerproject404nf@gmail.com"

# Option 1: Load from environment variable
# Option 2: Use fallback hardcoded password
EMAIL_APP_PASSWORD = os.getenv(
    "HEART_STROKE_EMAIL_APP_PASSWORD",
    "nowdlnospvmgsoth"      # <--- Your Gmail App Password (working)
)

# Check if password is loaded correctly
if EMAIL_APP_PASSWORD in ["your_app_password_here", "", None]:
    print("WARNING: Gmail App Password is NOT set correctly! Email alerts will fail.")
else:
    print("Email system ready: Gmail App Password loaded successfully.")

# --------------------------
# Stroke Risk Thresholds
# --------------------------
LOW_RISK_THRESHOLD = 0.33
HIGH_RISK_THRESHOLD = 0.66
