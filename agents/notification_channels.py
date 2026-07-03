"""
agents/notification_channels.py
─────────────────────────────────────────────────────────────────────────────
Notification channel abstraction for MedGuard.

Design decisions
────────────────
• Single abstract method `send()` rather than separate reminder/escalation
  methods.  The caller passes a MessageType enum to let the channel adapt
  formatting (e.g. SMS must be shorter than a webhook payload).

• ConsoleChannel is the default: it prints a Unicode-boxed message to stdout
  AND emits a structured log entry.  This gives the demo visual polish while
  still being machine-parseable.

• WebhookChannel is semi-real: it POSTs a JSON payload to any URL.  Works
  out-of-the-box with Slack incoming webhooks, n8n, Make (Integromat), etc.

• SMSChannel and EmailChannel are documented stubs.  The comment block inside
  each class is the complete "how to activate" guide for a developer.

┌───────────────────────────────────────────────────────────────────────────┐
│  SWAP POINT                                                               │
│                                                                           │
│  To add a new notification provider, subclass NotificationChannel,        │
│  implement send(), and register it in get_channel() below.               │
│  No changes to notifier_agent.py or the ADK tools are required.          │
└───────────────────────────────────────────────────────────────────────────┘
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# ── Message type enum ─────────────────────────────────────────────────────────

class MessageType(str, Enum):
    REMINDER    = "reminder"      # Sent to the patient at dose time
    ESCALATION  = "escalation"    # Sent to caregiver when dose is overdue
    SUMMARY     = "summary"       # Daily/weekly adherence report


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class NotificationResult:
    """
    Standardised result returned by every channel's send() call.

    All fields are JSON-serialisable so the result can travel through
    ADK tool responses without additional processing.
    """
    success: bool
    channel_name: str
    recipient_display: str      # First name / alias — never full PII
    message_type: str           # MessageType value
    timestamp_utc: str
    message_preview: str        # First 120 chars of message body
    delivery_id: str            # UUID or channel-specific ID
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "channel": self.channel_name,
            "recipient": self.recipient_display,
            "type": self.message_type,
            "timestamp_utc": self.timestamp_utc,
            "preview": self.message_preview,
            "delivery_id": self.delivery_id,
            "error": self.error,
        }


# ── Abstract base ─────────────────────────────────────────────────────────────

class NotificationChannel(ABC):
    """
    Abstract notification channel.

    Every concrete channel must implement send() and expose channel_name and
    is_available.  The caller (notifier_agent.py) never touches channel
    internals directly — only this interface.
    """

    @abstractmethod
    def send(
        self,
        recipient_display: str,
        message: str,
        message_type: MessageType,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> NotificationResult:
        """
        Deliver a message to the recipient via this channel.

        Parameters
        ----------
        recipient_display : str
            Human-readable name (first name / alias) for logging.
            Must NOT include patient_id, medical record numbers, or PII.
        message : str
            Full message text.  May be truncated by channels with limits (SMS).
        message_type : MessageType
            Helps the channel adapt formatting (e.g. shorter SMS body).
        metadata : dict, optional
            Channel-specific extras (e.g. phone number, email address, URL).
            These are never stored in the audit log.
        """
        ...

    @property
    @abstractmethod
    def channel_name(self) -> str:
        """Short identifier used in logs and NotificationResult."""
        ...

    @property
    def is_available(self) -> bool:
        """Return True if the channel is ready to send (config complete)."""
        return True

    def _make_result(
        self,
        success: bool,
        recipient_display: str,
        message_type: MessageType,
        message: str,
        delivery_id: Optional[str] = None,
        error: Optional[str] = None,
    ) -> NotificationResult:
        """Convenience factory for building a NotificationResult."""
        return NotificationResult(
            success=success,
            channel_name=self.channel_name,
            recipient_display=recipient_display,
            message_type=message_type.value,
            timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            message_preview=message[:120],
            delivery_id=delivery_id or str(uuid.uuid4()),
            error=error,
        )


# ── ConsoleChannel ────────────────────────────────────────────────────────────

class ConsoleChannel(NotificationChannel):
    """
    Default demo channel: prints a Unicode-boxed notification to stdout
    and emits a structured logger.info record.

    No configuration required.  Works fully offline.
    """

    # Box width (characters)
    _WIDTH = 64

    @property
    def channel_name(self) -> str:
        return "console"

    def send(
        self,
        recipient_display: str,
        message: str,
        message_type: MessageType,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> NotificationResult:
        header = self._header(message_type)
        box = self._render_box(header, message)
        print(box, flush=True)
        logger.info(
            "[%s] %s → %s: %s",
            self.channel_name,
            message_type.value,
            recipient_display,
            message[:80],
        )
        return self._make_result(True, recipient_display, message_type, message)

    # ── Rendering helpers ─────────────────────────────────────────────────────

    @classmethod
    def _header(cls, msg_type: MessageType) -> str:
        return {
            MessageType.REMINDER:   "💊  MedGuard Dose Reminder",
            MessageType.ESCALATION: "⚠️   MedGuard Caregiver Alert",
            MessageType.SUMMARY:    "📊  MedGuard Daily Summary",
        }.get(msg_type, "🔔  MedGuard Notification")

    @classmethod
    def _render_box(cls, header: str, body: str) -> str:
        w = cls._WIDTH
        top    = "┌" + "─" * w + "┐"
        sep    = "├" + "─" * w + "┤"
        bottom = "└" + "─" * w + "┘"

        def row(text: str = "") -> str:
            # Pad to width, handle unicode width naively
            visible = text.rstrip()
            return "│ " + visible.ljust(w - 2) + " │"

        lines = [top, row(f" {header}"), sep]
        for paragraph in body.split("\n"):
            # Wrap long lines
            while len(paragraph) > w - 4:
                lines.append(row(paragraph[: w - 4]))
                paragraph = "  " + paragraph[w - 4:]
            lines.append(row(paragraph))
        lines.append(bottom)
        return "\n".join(lines)


# ── WebhookChannel ────────────────────────────────────────────────────────────

class WebhookChannel(NotificationChannel):
    """
    Semi-real channel: POSTs a JSON payload to a configurable URL.

    Compatible with Slack incoming webhooks, n8n, Make (Integromat),
    or any custom HTTP receiver.

    Set ESCALATION_WEBHOOK_URL in .env to activate for escalations.
    """

    def __init__(self, url: str, timeout: int = 8) -> None:
        self._url = url
        self._timeout = timeout

    @property
    def channel_name(self) -> str:
        return "webhook"

    @property
    def is_available(self) -> bool:
        return bool(self._url and self._url.startswith("http"))

    def send(
        self,
        recipient_display: str,
        message: str,
        message_type: MessageType,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> NotificationResult:
        payload = {
            "source": "medguard",
            "type": message_type.value,
            "recipient": recipient_display,
            "message": message,
            "metadata": metadata or {},
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        try:
            import httpx
            resp = httpx.post(self._url, json=payload, timeout=self._timeout)
            success = resp.status_code < 300
            error = None if success else f"HTTP {resp.status_code}: {resp.text[:80]}"
            logger.info(
                "WebhookChannel: POST %s → %d (%s)",
                self._url,
                resp.status_code,
                message_type.value,
            )
            return self._make_result(success, recipient_display, message_type, message, error=error)
        except Exception as exc:
            logger.warning("WebhookChannel: send failed (%s); falling back to console", exc)
            # Fallback to console so escalations are never silently dropped
            ConsoleChannel().send(recipient_display, message, message_type, metadata)
            return self._make_result(
                False, recipient_display, message_type, message,
                error=str(exc),
            )


# ── SMSChannel (stub) ─────────────────────────────────────────────────────────

class SMSChannel(NotificationChannel):
    """
    STUB — Twilio / Vonage / AWS SNS integration.

    ── HOW TO ACTIVATE ─────────────────────────────────────────────────────────
    1.  pip install twilio
    2.  Add to .env:
            TWILIO_ACCOUNT_SID=ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
            TWILIO_AUTH_TOKEN=your_auth_token
            TWILIO_FROM_NUMBER=+1xxxxxxxxxx
    3.  Implement send() below using twilio.rest.Client:

            from twilio.rest import Client
            client = Client(account_sid, auth_token)
            msg = client.messages.create(
                body=message[:160],          # SMS character limit
                from_=from_number,
                to=metadata.get("phone"),
            )
            delivery_id = msg.sid

    4.  Register in get_channel() below: return SMSChannel() for "sms".
    5.  Update caregiver contact_method to "sms" in demo_patients.json.
    ─────────────────────────────────────────────────────────────────────────────
    """

    @property
    def channel_name(self) -> str:
        return "sms"

    @property
    def is_available(self) -> bool:
        return False  # Change to True once credentials are configured

    def send(
        self,
        recipient_display: str,
        message: str,
        message_type: MessageType,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> NotificationResult:
        # ── SWAP POINT — implement Twilio/Vonage/SNS call here ────────────────
        raise NotImplementedError(
            "SMSChannel is a stub.  See the HOW TO ACTIVATE comment above."
        )


# ── EmailChannel (stub) ───────────────────────────────────────────────────────

class EmailChannel(NotificationChannel):
    """
    STUB — SendGrid / AWS SES / Mailgun integration.

    ── HOW TO ACTIVATE ─────────────────────────────────────────────────────────
    1.  pip install sendgrid
    2.  Add to .env:
            SENDGRID_API_KEY=SG.xxxxxxxx
            EMAIL_FROM_ADDRESS=alerts@medguard.example
    3.  Implement send() below:

            from sendgrid import SendGridAPIClient
            from sendgrid.helpers.mail import Mail
            mail = Mail(
                from_email=from_address,
                to_emails=metadata.get("email"),
                subject=f"MedGuard {message_type.value.title()} Alert",
                plain_text_content=message,
            )
            resp = SendGridAPIClient(api_key).send(mail)
            delivery_id = resp.headers.get("X-Message-Id")

    4.  Register in get_channel() below: return EmailChannel() for "email".
    ─────────────────────────────────────────────────────────────────────────────
    """

    @property
    def channel_name(self) -> str:
        return "email"

    @property
    def is_available(self) -> bool:
        return False

    def send(
        self,
        recipient_display: str,
        message: str,
        message_type: MessageType,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> NotificationResult:
        # ── SWAP POINT — implement SendGrid/SES/Mailgun call here ─────────────
        raise NotImplementedError(
            "EmailChannel is a stub.  See the HOW TO ACTIVATE comment above."
        )


# ─────────────────────────────────────────────────────────────────────────────
# Channel factory
# ─────────────────────────────────────────────────────────────────────────────

def get_channel(contact_method: str, contact_value: str = "") -> NotificationChannel:
    """
    Return the appropriate NotificationChannel for the given contact method.

    ── SWAP POINT ───────────────────────────────────────────────────────────────
    To add a new provider, add an elif branch here and return your subclass.
    The rest of the system (notifier_agent.py) requires no changes.
    ─────────────────────────────────────────────────────────────────────────────

    Parameters
    ----------
    contact_method : str
        Value from Caregiver.contact_method: "console" | "webhook" | "sms_sim" |
        "sms" | "email".
    contact_value : str
        URL (webhook), phone number (sms/sms_sim), email address, or "" (console).
    """
    if contact_method == "webhook" and contact_value.startswith("http"):
        return WebhookChannel(url=contact_value)

    elif contact_method == "sms":
        # ── SWAP POINT — return SMSChannel() once credentials are set ─────────
        logger.warning(
            "get_channel: 'sms' requested but SMSChannel is a stub — "
            "falling back to console."
        )
        return ConsoleChannel()

    elif contact_method == "email":
        # ── SWAP POINT — return EmailChannel() once credentials are set ───────
        logger.warning(
            "get_channel: 'email' requested but EmailChannel is a stub — "
            "falling back to console."
        )
        return ConsoleChannel()

    else:
        # "console" or "sms_sim" → ConsoleChannel
        return ConsoleChannel()
