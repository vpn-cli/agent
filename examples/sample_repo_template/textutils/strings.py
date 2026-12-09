"""String manipulation helpers."""


def slugify(text: str) -> str:
    """Convert text into a lowercase hyphen-separated slug."""
    chars: list[str] = []
    for ch in text.lower().strip():
        if ch.isalnum():
            chars.append(ch)
        elif ch.isspace() or ch in "-_":
            chars.append("-")
    return "".join(chars).strip("-")


def is_palindrome(text: str) -> bool:
    """Return True if alphanumeric characters in text read the same forwards and backwards."""
    cleaned = "".join(ch for ch in text if ch.isalnum())
    return cleaned == cleaned[::-1]
