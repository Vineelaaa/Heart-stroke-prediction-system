import smtplib
from email.message import EmailMessage
from config import SENDER_EMAIL, EMAIL_APP_PASSWORD

def send_email(recipient_email, subject="Heart Stroke Detected", body="Heart Stroke Detected"):
    if not recipient_email:
        return

    newMessage = EmailMessage()
    newMessage["Subject"] = subject
    newMessage["From"] = SENDER_EMAIL
    newMessage["To"] = recipient_email
    newMessage.set_content(body)

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(SENDER_EMAIL, EMAIL_APP_PASSWORD)
        smtp.send_message(newMessage)
