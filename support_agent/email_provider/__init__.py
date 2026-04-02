import asyncio
import email as email_module
import imaplib
import logging
import os
import smtplib
import ssl
from abc import ABC, abstractmethod
from typing import Any, cast
from email.header import decode_header, make_header
from email.message import EmailMessage
from email.utils import parseaddr

from ..constants import SYSTEM_SENDERS


logger = logging.getLogger(__name__)
EmailData = dict[str, Any]


class ProviderReadError(Exception):
    """Raised when unread email retrieval fails."""


class ProviderSendError(Exception):
    """Raised when sending an outbound email fails."""


class ProviderMarkProcessedError(Exception):
    """Raised when marking an email as processed fails."""


def get_required_env(name: str) -> str:
    """Load a required credential/config env var without logging its value."""
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"Missing required environment variable: {name}")
    return value


def decode_mime_header(value: str) -> str:
    """Decode a MIME-encoded header into plain text."""
    if not value:
        return ""
    try:
        return str(make_header(decode_header(value)))
    except (UnicodeDecodeError, ValueError, TypeError) as exc:
        logger.warning("Failed to decode MIME header %r: %s", value, exc)
        return value


def extract_text_from_message(message: email_module.message.Message) -> str:
    """Extract the text/plain body from an email message."""
    if message.is_multipart():
        for part in message.walk():
            if part.get_content_maintype() == "multipart":
                continue
            if part.get_content_type() != "text/plain":
                continue
            if part.get("Content-Disposition", "").lower().startswith("attachment"):
                continue
            payload_obj = part.get_payload(decode=True)
            payload = payload_obj if isinstance(payload_obj, bytes) else b""
            charset = part.get_content_charset() or "utf-8"
            try:
                return payload.decode(charset, errors="ignore").strip()
            except (LookupError, UnicodeDecodeError) as exc:
                logger.warning(
                    "Failed to decode multipart payload with charset=%r: %s; falling back to utf-8",
                    charset,
                    exc,
                )
                return payload.decode("utf-8", errors="ignore").strip()

    payload_obj = message.get_payload(decode=True)
    payload = payload_obj if isinstance(payload_obj, bytes) else b""
    charset = message.get_content_charset() or "utf-8"
    try:
        return payload.decode(charset, errors="ignore").strip()
    except (LookupError, UnicodeDecodeError) as exc:
        logger.warning(
            "Failed to decode payload with charset=%r: %s; falling back to utf-8",
            charset,
            exc,
        )
        return payload.decode("utf-8", errors="ignore").strip()


class EmailProvider(ABC):
    @abstractmethod
    async def fetch_unread(self) -> list[EmailData]:
        pass

    @abstractmethod
    async def send_reply(self, email_data: EmailData, subject: str, body: str) -> None:
        pass

    @abstractmethod
    async def mark_processed(self, email_data: EmailData) -> None:
        pass


class IMAPSMTPProvider(EmailProvider):
    """Provider implementation using IMAP for reads and SMTP for sends."""

    def __init__(self) -> None:
        self.email_host = get_required_env("EMAIL_HOST")
        self.email_port = int(os.environ.get("EMAIL_PORT", "993"))
        self.email_username = get_required_env("EMAIL_USERNAME")
        self.email_password = get_required_env("EMAIL_PASSWORD")
        self.smtp_host = get_required_env("SMTP_HOST")
        self.smtp_port = int(os.environ.get("SMTP_PORT", "465"))
        self.ssl_context = ssl.create_default_context()
        logger.info(
            "Loaded IMAP/SMTP configuration for user=%s host=%s smtp_host=%s",
            self.email_username,
            self.email_host,
            self.smtp_host,
        )

    def _imap_login(self, readonly: bool = False) -> imaplib.IMAP4_SSL:
        mail = imaplib.IMAP4_SSL(
            self.email_host,
            self.email_port,
            ssl_context=self.ssl_context,
        )
        mail.login(self.email_username, self.email_password)
        mail.select("INBOX", readonly=readonly)
        logger.info(
            "IMAP login success for %s on %s:%s",
            self.email_username,
            self.email_host,
            self.email_port,
        )
        return mail

    def _fetch_unread_sync(self) -> list[EmailData]:
        mail = self._imap_login(readonly=True)
        try:
            status, data = mail.uid("search", cast(Any, None), "(UNSEEN)")
            if status != "OK":
                logger.warning("IMAP search failed with status=%s", status)
                return []

            emails = []
            unread_uids = data[0].split()[:10]
            logger.info("Unread messages found: %s", len(unread_uids))
            for uid in unread_uids:
                fetch_status, msg_data = mail.uid("fetch", uid, "(RFC822)")
                if fetch_status != "OK" or not msg_data:
                    logger.warning("Failed to fetch unread message with uid=%s", uid.decode())
                    continue

                raw_message = b""
                for part in msg_data:
                    if isinstance(part, tuple) and len(part) > 1:
                        raw_message = part[1]
                        break
                if not raw_message:
                    continue

                message = email_module.message_from_bytes(raw_message)
                sender = parseaddr(message.get("From", ""))[1].strip().lower()
                subject = decode_mime_header(message.get("Subject", ""))
                body = extract_text_from_message(message)
                thread_id = message.get("Message-ID")

                if self._should_skip_email(sender, subject):
                    logger.info(
                        "Skipping potential loop/system message from=%s subject=%r",
                        sender,
                        subject,
                    )
                    continue

                logger.info("Fetched unread message from=%s subject=%r", sender, subject)
                emails.append(
                    {
                        "id": uid.decode(),
                        "from": sender,
                        "subject": subject,
                        "body": body,
                        "thread_id": thread_id,
                    }
                )

            return emails
        except imaplib.IMAP4.error as exc:
            logger.exception("IMAP error while fetching unread messages: %s", exc)
            raise ProviderReadError("IMAP error while fetching unread messages") from exc
        except Exception as exc:
            logger.exception("Unexpected error while fetching unread messages: %s", exc)
            raise ProviderReadError("Unexpected error while fetching unread messages") from exc
        finally:
            try:
                mail.close()
            except imaplib.IMAP4.error as exc:
                logger.warning("Failed to close IMAP mailbox cleanly: %s", exc)
            try:
                mail.logout()
            except imaplib.IMAP4.error as exc:
                logger.warning("Failed to logout IMAP session cleanly: %s", exc)

    async def fetch_unread(self) -> list[EmailData]:
        try:
            return await asyncio.to_thread(self._fetch_unread_sync)
        except ProviderReadError as exc:
            logger.error("Unread email fetch failed; returning empty batch: %s", exc)
            return []

    def _send_reply_sync(self, email_data: EmailData, subject: str, body: str) -> None:
        try:
            recipient = email_data["from"]
            message = EmailMessage()
            message["From"] = self.email_username
            message["To"] = recipient
            message["Subject"] = subject if subject.lower().startswith("re:") else f"Re: {subject}"
            if email_data.get("thread_id"):
                message["In-Reply-To"] = email_data["thread_id"]
                message["References"] = email_data["thread_id"]
            message.set_content(body)

            with smtplib.SMTP_SSL(
                self.smtp_host,
                self.smtp_port,
                context=self.ssl_context,
                timeout=30,
            ) as smtp:
                smtp.login(self.email_username, self.email_password)
                logger.info(
                    "SMTP login success for %s on %s:%s",
                    self.email_username,
                    self.smtp_host,
                    self.smtp_port,
                )
                smtp.send_message(message)
                logger.info("Email sent to=%s subject=%r", recipient, message["Subject"])
        except (smtplib.SMTPException, OSError, ValueError) as exc:
            logger.exception(
                "Failed to send email to=%s subject=%r: %s",
                email_data.get("from", ""),
                subject,
                exc,
            )
            raise ProviderSendError(
                f"Failed to send email to {email_data.get('from', '')}"
            ) from exc

    async def send_reply(self, email_data: EmailData, subject: str, body: str) -> None:
        await asyncio.to_thread(self._send_reply_sync, email_data, subject, body)

    def _mark_processed_sync(self, email_data: EmailData) -> None:
        mail = self._imap_login(readonly=False)
        try:
            mail.uid("store", email_data["id"], "+FLAGS", "(\\Seen)")
            logger.info(
                "Marked message as processed uid=%s from=%s subject=%r",
                email_data["id"],
                email_data["from"],
                email_data["subject"],
            )
        except imaplib.IMAP4.error as exc:
            logger.exception("IMAP error while marking message processed: %s", exc)
            raise ProviderMarkProcessedError(
                f"Failed to mark message {email_data.get('id', '')} as processed"
            ) from exc
        finally:
            try:
                mail.close()
            except imaplib.IMAP4.error as exc:
                logger.warning("Failed to close IMAP mailbox cleanly: %s", exc)
            try:
                mail.logout()
            except imaplib.IMAP4.error as exc:
                logger.warning("Failed to logout IMAP session cleanly: %s", exc)

    async def mark_processed(self, email_data: EmailData) -> None:
        await asyncio.to_thread(self._mark_processed_sync, email_data)

    def _should_skip_email(self, sender: str, subject: str) -> bool:
        """Skip self-sent or system-generated emails to reduce loop risk."""
        normalized_sender = sender.strip().lower()
        normalized_subject = subject.strip().lower()
        own_address = self.email_username.strip().lower()

        if not normalized_sender:
            return True
        if normalized_sender == own_address:
            return True
        if self._is_system_email(sender):
            return True
        if normalized_subject.startswith("re: escalation:"):
            return True
        return False

    def _is_system_email(self, sender: str) -> bool:
        normalized = sender.strip().lower()
        return any(system_sender in normalized for system_sender in SYSTEM_SENDERS)
