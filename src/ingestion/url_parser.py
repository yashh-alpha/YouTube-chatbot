from urllib.parse import parse_qs, urlparse


def extract_video_id(url_or_id: str) -> str:
    """Return the 11-character YouTube video ID from a URL or raw ID."""
    value = url_or_id.strip()

    # If the user already pasted just the 11-character video ID
    if len(value) == 11 and "/" not in value and "?" not in value:
        return value

    parsed = urlparse(value)
    host = parsed.netloc.lower().removeprefix("www.")

    # Short links like https://youtu.be/VIDEO_ID
    if host == "youtu.be":
        video_id = parsed.path.lstrip("/").split("/")[0]

    # Standard links like https://www.youtube.com/watch?v=VIDEO_ID
    elif host in {"youtube.com", "m.youtube.com"} and parsed.path == "/watch":
        video_id = parse_qs(parsed.query).get("v", [""])[0]

    # Shorts or embed links like /shorts/VIDEO_ID or /embed/VIDEO_ID
    elif host in {"youtube.com", "m.youtube.com"} and parsed.path.startswith(("/shorts/", "/embed/")):
        parts = [part for part in parsed.path.split("/") if part]
        video_id = parts[1] if len(parts) > 1 else ""
    else:
        video_id = ""

    if len(video_id) != 11:
        raise ValueError(f"Could not find a valid YouTube video ID in: {url_or_id}")

    return video_id

def get_thumbnail_urls(video_id: str) -> list[str]:
    """Return ordered YouTube thumbnail URLs from highest to fallback quality."""
    return [
        f"https://img.youtube.com/vi/{video_id}/maxresdefault.jpg",
        f"https://img.youtube.com/vi/{video_id}/sddefault.jpg",
        f"https://img.youtube.com/vi/{video_id}/hqdefault.jpg",
    ]
