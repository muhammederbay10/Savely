"""Masks an email for showing it, so the Instagram confirmation names it without revealing it."""

from typing import Final

_MASK: Final = "***"


def mask_email(email: str) -> str:
    """Keep the first letter of the name and of the domain, and the domain's ending.

    `jane.doe@gmail.com` becomes `j***@g***.com`. The result is what the
    Instagram confirmation shows, and the only form of the email Savely keeps.

    Args:
        email: A verified email address.

    Returns:
        The masked address. Parts that are missing are masked entirely.
    """
    name, _, domain = email.strip().rpartition("@")
    domain_name, dot, ending = domain.rpartition(".")
    masked_name = f"{name[:1]}{_MASK}"
    masked_domain = f"{domain_name[:1]}{_MASK}{dot}{ending}" if dot else _MASK
    return f"{masked_name}@{masked_domain}"
