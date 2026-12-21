"""Shared image/message validation and optional decoding; no model imports."""

import base64
import binascii
from contextlib import contextmanager

from .errors import ValidationError

MAX_IMAGES = 10
MAX_IMAGE_BYTES = 10 * 1024 * 1024
IMAGE_MIME_TYPES = ("image/png", "image/jpeg", "image/webp")
IMAGE_PREFIXES = tuple(f"data:{mime};base64," for mime in IMAGE_MIME_TYPES)


def image_capabilities(*, messages=False, max_images=MAX_IMAGES, max_image_bytes=MAX_IMAGE_BYTES):
    """Create an independent declaration using the common image contract."""
    return {"images": True, "messages": messages, "max_images": max_images,
            "max_image_bytes": max_image_bytes, "image_mime_types": list(IMAGE_MIME_TYPES)}


def image_source(value):
    """Accept inline images only, including OpenAI-style image_url blocks."""
    if isinstance(value, dict):
        kind = value.get("type")
        key = "image" if kind == "image" else "image_url"
        if kind not in ("image", "image_url") or set(value) != {"type", key}:
            raise ValidationError("Image blocks require type and image or image_url")
        value = value[key]
        if key == "image_url" and isinstance(value, dict):
            if set(value) - {"url", "detail"} or value.get("detail", "auto") != "auto":
                raise ValidationError("image_url requires url and optional detail=auto")
            value = value.get("url")
    if not isinstance(value, str) or not value.startswith(IMAGE_PREFIXES):
        raise ValidationError("Images require inline base64 PNG, JPEG or WebP data URIs; paths and URLs are unsupported")
    encoded = value.split(",", 1)[1]
    if not encoded or len(encoded) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
        raise ValidationError("Each image must contain 1..10485760 decoded bytes")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValidationError("Invalid image base64 data") from exc
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise ValidationError("Each image must contain 1..10485760 decoded bytes")
    return value


def validate_media(request):
    """Validate explicit media without interpreting ordinary JSON state arrays."""
    kind = request.get("state_format")
    state = request["state"]
    if kind is not None:
        if kind not in ("text", "json", "messages"):
            raise ValidationError("state_format must be text, json or messages")
        if kind == "text" and not isinstance(state, str):
            raise ValidationError("state_format=text requires a string state")
        if kind == "json" and not isinstance(state, (dict, list)):
            raise ValidationError("state_format=json requires an object or array state")
    images = request.get("images", [])
    if not isinstance(images, list):
        raise ValidationError("images must be an array of inline images")
    count = len(images)
    if count > MAX_IMAGES:
        raise ValidationError("A request supports at most 10 images")
    for image in images:
        image_source(image)
    if kind == "messages":
        if not isinstance(state, list) or not state:
            raise ValidationError("state_format=messages requires a nonempty message array")
        for message in state:
            if (not isinstance(message, dict) or set(message) != {"role", "content"}
                    or message.get("role") not in ("system", "user", "assistant", "tool")):
                raise ValidationError("Messages require role (system/user/assistant/tool) and content")
            content = message["content"]
            if isinstance(content, str):
                continue
            if not isinstance(content, list) or not content:
                raise ValidationError("Message content must be text or a nonempty text/image block array")
            for part in content:
                if not isinstance(part, dict):
                    raise ValidationError("Message content blocks must be objects")
                if part.get("type") in ("text", "input_text"):
                    if set(part) != {"type", "text"} or not isinstance(part["text"], str):
                        raise ValidationError("Text blocks require type and string text")
                else:
                    count += 1
                    if count > MAX_IMAGES:
                        raise ValidationError("A request supports at most 10 images")
                    image_source(part)


def has_media(request):
    return bool(request.get("images")) or request.get("state_format") == "messages"


def validate_capabilities(request, capabilities, *, model_id="selected"):
    """Apply model-specific limits after the common inline-image validation."""
    if has_media(request) and not capabilities.get("images"):
        raise ValidationError(f"Model {model_id} does not support images or message states")
    if request.get("state_format") == "messages" and not capabilities.get("messages"):
        raise ValidationError(f"Model {model_id} does not support message states")
    sources = list(request.get("images", []))
    if request.get("state_format") == "messages":
        for message in request["state"]:
            if isinstance(message["content"], list):
                sources.extend(part for part in message["content"] if part.get("type") not in ("text", "input_text"))
    if len(sources) > capabilities.get("max_images", MAX_IMAGES):
        raise ValidationError("Image count exceeds the selected model's limit")
    for source in sources:
        uri = image_source(source)
        prefix, encoded = uri.split(",", 1)
        mime = prefix[5:].split(";", 1)[0]
        if mime not in capabilities.get("image_mime_types", IMAGE_MIME_TYPES):
            raise ValidationError("Image format is unsupported by the selected model")
        size = len(encoded) // 4 * 3 - (len(encoded) - len(encoded.rstrip("=")))
        if size > capabilities.get("max_image_bytes", MAX_IMAGE_BYTES):
            raise ValidationError("Image size exceeds the selected model's limit")


@contextmanager
def open_image_attachments(sources):
    """Decode ordered RGB attachments and release them on success or failure.

    Pillow stays optional until a backend actually needs decoded images.
    Native processors that accept data URIs can consume image_source() directly.
    """
    if not sources:
        yield []
        return

    from PIL import Image, UnidentifiedImageError
    import io

    images = []
    try:
        try:
            for source in sources:
                declared, encoded = image_source(source).split(",", 1)
                with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
                    expected = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
                    if expected.get(image.format) != declared[5:].split(";", 1)[0]:
                        raise ValidationError("Inline image format does not match its MIME type")
                    images.append(image.convert("RGB"))
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise ValidationError("Cannot decode inline image data") from exc
        yield images
    finally:
        for image in images:
            image.close()
