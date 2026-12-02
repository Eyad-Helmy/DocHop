"""Read repository text using the physical lines numbered by Python's AST."""
from io import BytesIO
from pathlib import Path
from tokenize import detect_encoding


def read_source(path: Path) -> str:
    if path.suffix.lower() != ".py":
        return path.read_text(encoding="utf-8")
    # Normalize before reading the encoding cookie so CR-only files work too.
    data = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    encoding, _ = detect_encoding(BytesIO(data).readline)
    try:
        return data.decode(encoding)
    except LookupError as error:
        raise SyntaxError(f"Invalid Python source encoding: {encoding}") from error


def physical_lines(source: str) -> list[str]:
    return source.removesuffix("\n").split("\n") if source else []
