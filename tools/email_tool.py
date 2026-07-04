"""
Tool: send_summary_email
Drafts and sends an email summarizing a project match or collaboration
proposal via SMTP. If SMTP credentials are not configured, runs in a safe
DRY-RUN mode: it prints/returns the drafted email instead of sending it.

IMPORTANT: The agent MUST show the drafted email to the user and get explicit
confirmation before this tool is actually invoked to send. That confirmation
step lives in agent/router.py, not here - this module just sends what it's told.
"""
import os
import smtplib
import sys
from email.mime.text import MIMEText
from email.utils import formataddr

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

TOOL_SCHEMA = {
    "name": "send_summary_email",
    "description": (
        "Sends an email summarizing a faculty match or collaboration proposal. "
        "ONLY call this after the user has explicitly confirmed they want the email sent, "
        "including confirming the recipient address and reviewing the drafted content."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "to_email": {"type": "string", "description": "Recipient email address."},
            "subject": {"type": "string", "description": "Email subject line."},
            "body": {"type": "string", "description": "Plain-text email body summarizing the match/proposal."},
        },
        "required": ["to_email", "subject", "body"],
    },
}


def run(to_email: str, subject: str, body: str) -> dict:
    if not config.SMTP_USERNAME or not config.SMTP_PASSWORD:
        return {
            "sent": False,
            "dry_run": True,
            "message": (
                "SMTP credentials are not configured, so this ran in DRY-RUN mode. "
                "No email was actually sent. Configure SMTP_USERNAME / SMTP_PASSWORD in "
                ".env to enable real sending."
            ),
            "would_have_sent": {"to": to_email, "subject": subject, "body": body},
        }

    msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"] = subject
    msg["From"] = formataddr((config.SMTP_FROM_NAME, config.SMTP_USERNAME))
    msg["To"] = to_email

    try:
        with smtplib.SMTP(config.SMTP_HOST, config.SMTP_PORT, timeout=20) as server:
            server.starttls()
            server.login(config.SMTP_USERNAME, config.SMTP_PASSWORD)
            server.sendmail(config.SMTP_USERNAME, [to_email], msg.as_string())
        return {"sent": True, "to": to_email, "subject": subject}
    except Exception as e:
        return {"sent": False, "error": str(e), "message": "Failed to send email via SMTP."}
