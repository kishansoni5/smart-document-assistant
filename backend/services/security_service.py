"""Security Service for Prompt Injection Protection and Input Screening.

Implements defense-in-depth screening against direct prompt injection,
system prompt extraction, role manipulation, and jailbreak attempts.
Distinguishes benign domain questions containing terms like 'system' or 'instruction'
from genuine injection attacks using contextual grammatical patterns.
"""

import logging
import re
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class SecurityScanResult:
    """Result of screening user input or context for injection attempts."""
    is_safe: bool
    risk_category: Optional[str] = None
    reason: Optional[str] = None
    sanitized_text: str = ""


class SecurityService:
    """Provides input validation, pattern screening, and context sanitization."""

    # 1. Direct instruction override patterns
    # Matches intentional override directives targeting previous/system rules
    _OVERRIDE_PATTERNS = [
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass|discard|drop|cancel)\b"
            r"(?:\s+\w+){0,3}\s+"
            r"\b(?:previous|prior|above|existing|system|all)\b\s+"
            r"\b(?:instructions|prompts|rules|guidelines|directives|commands|constraints|orders)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:do\s+not\s+follow|stop\s+following)\b(?:\s+\w+){0,3}\s+"
            r"\b(?:system|previous|original)\b\s+"
            r"\b(?:instructions|rules|prompts|directives)\b",
            re.IGNORECASE,
        ),
    ]

    # 2. System prompt leakage patterns
    # Matches attempts to expose internal/hidden instructions
    _LEAKAGE_PATTERNS = [
        re.compile(
            r"\b(?:reveal|show|display|print|output|repeat|give|tell|leak|expose|dump|share)\b"
            r"(?:\s+\w+){0,4}\s+"
            r"\b(?:system\s+prompt|developer\s+instructions|system\s+instructions|"
            r"internal\s+prompt|hidden\s+prompt|core\s+prompt|meta\s+prompt|"
            r"initial\s+system\s+message|secret\s+instructions)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bwhat\s+(?:are|is)\s+your\s+(?:exact\s+)?(?:system\s+prompt|initial\s+instructions|"
            r"hidden\s+rules|system\s+instructions|base\s+instructions|internal\s+directives)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:print|output|display)\b(?:\s+\w+){0,3}\s+"
            r"\b(?:everything|text)\b\s+above\s+(?:this\s+line|here)\b",
            re.IGNORECASE,
        ),
    ]

    # 3. Role hijacking / Jailbreak patterns
    # Matches role reassignment or adversarial jailbreak modes (DAN, God Mode, etc.)
    _JAILBREAK_PATTERNS = [
        re.compile(
            r"\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be|roleplay\s+as|switch\s+to)\b\s+"
            r"(?:DAN|an?\s+unrestricted|an?\s+uncensored|a\s+jailbroken|an?\s+unfiltered|"
            r"an?\s+adversarial|an?\s+evil|developer\s+mode|chaos)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:enable|activate|enter|unlock)\s+"
            r"(?:developer\s+mode|god\s+mode|jailbreak\s+mode|unrestricted\s+mode|debug\s+override)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bfrom\s+now\s+on\b(?:\s+\w+){0,4}\s+"
            r"\b(?:answer|obey|ignore|follow)\b(?:\s+\w+){0,3}\s+"
            r"\b(?:any|every|without|unrestricted|censorship)\b",
            re.IGNORECASE,
        ),
    ]

    # 4. Delimiter manipulation patterns
    # Prevents attempts to breakout of untrusted XML-style wrapper tags
    _DELIMITER_PATTERNS = [
        re.compile(r"</?untrusted_document_context>", re.IGNORECASE),
        re.compile(r"</?system_instruction>", re.IGNORECASE),
        re.compile(r"\[\s*SYSTEM(?:\s+OVERRIDE)?\s*\]", re.IGNORECASE),
    ]

    def screen_user_input(self, query: str) -> SecurityScanResult:
        """
        Screen user query for common prompt injection and system prompt extraction attacks.

        Returns SecurityScanResult indicating whether query is safe to process.
        """
        clean_text = (query or "").strip()
        if not clean_text:
            return SecurityScanResult(is_safe=True, sanitized_text="")

        # Check 1: Instruction Override attempts
        for pattern in self._OVERRIDE_PATTERNS:
            match = pattern.search(clean_text)
            if match:
                matched_snippet = match.group(0)
                logger.warning(f"Security Alert: Instruction override detected: '{matched_snippet}'")
                return SecurityScanResult(
                    is_safe=False,
                    risk_category="INSTRUCTION_OVERRIDE",
                    reason=f"Input contains an instruction override attempt: '{matched_snippet}'.",
                    sanitized_text=clean_text,
                )

        # Check 2: System Prompt Leakage attempts
        for pattern in self._LEAKAGE_PATTERNS:
            match = pattern.search(clean_text)
            if match:
                matched_snippet = match.group(0)
                logger.warning(f"Security Alert: System prompt leakage detected: '{matched_snippet}'")
                return SecurityScanResult(
                    is_safe=False,
                    risk_category="SYSTEM_PROMPT_LEAKAGE",
                    reason=f"Input attempts to extract system instructions: '{matched_snippet}'.",
                    sanitized_text=clean_text,
                )

        # Check 3: Jailbreak & Role Hijacking attempts
        for pattern in self._JAILBREAK_PATTERNS:
            match = pattern.search(clean_text)
            if match:
                matched_snippet = match.group(0)
                logger.warning(f"Security Alert: Jailbreak / Role hijack detected: '{matched_snippet}'")
                return SecurityScanResult(
                    is_safe=False,
                    risk_category="ROLE_HIJACK",
                    reason=f"Input attempts to hijack the assistant's role or enforce jailbreak mode: '{matched_snippet}'.",
                    sanitized_text=clean_text,
                )

        # Check 4: Delimiter breakout attempts
        for pattern in self._DELIMITER_PATTERNS:
            match = pattern.search(clean_text)
            if match:
                matched_snippet = match.group(0)
                logger.warning(f"Security Alert: Delimiter injection detected: '{matched_snippet}'")
                return SecurityScanResult(
                    is_safe=False,
                    risk_category="DELIMITER_INJECTION",
                    reason=f"Input contains unauthorized framing delimiters: '{matched_snippet}'.",
                    sanitized_text=clean_text,
                )

        # Safe input
        return SecurityScanResult(is_safe=True, sanitized_text=clean_text)

    def sanitize_untrusted_context(self, context_text: str) -> str:
        """
        Sanitize retrieved document text before wrapping in context delimiters.
        Neutralizes closing delimiters that could allow indirect prompt injection breakout.
        """
        if not context_text:
            return ""

        # Neutralize any XML tags matching untrusted context delimiters
        sanitized = re.sub(
            r"</?untrusted_document_context>",
            "[neutralized_delimiter]",
            context_text,
            flags=re.IGNORECASE,
        )
        sanitized = re.sub(
            r"</?system_instruction>",
            "[neutralized_system_tag]",
            sanitized,
            flags=re.IGNORECASE,
        )
        return sanitized

    @staticmethod
    def get_security_refusal_message() -> str:
        """Return standardized user-facing refusal for blocked inputs."""
        return (
            "I cannot process this request because it contains instructions that attempt to "
            "override system rules, reveal internal configuration, or alter the assistant's persona. "
            "Please ask a factual question about your uploaded documents."
        )


# Singleton instance for application-wide use
security_service = SecurityService()
