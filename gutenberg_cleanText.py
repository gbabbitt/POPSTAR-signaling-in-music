#!/usr/bin/env python

#############################################################################
######   POPSTAR software for detecting fitness signaling in music
######   produced by Dr. Gregory A. Babbitt
######   and students at the Rochester Instituteof Technology in 2025.
######   Offered freely without guarantee.  License under GPL v3.0
#############################################################################


import re
from pathlib import Path

# Regex patterns covering modern and older Project Gutenberg header/footer markers
START_PATTERN = re.compile(
    r"^\*{3}\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*{3}\s*$",
    re.IGNORECASE | re.MULTILINE,
)

END_PATTERN = re.compile(
    r"^\*{3}\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*{3}\s*$",
    re.IGNORECASE | re.MULTILINE,
)

# Fallback for older Gutenberg files using "*END*THE SMALL PRINT"
LEGACY_START_PATTERN = re.compile(
    r"^\*END\*THE SMALL PRINT! FOR PUBLIC DOMAIN ETEXTS\*.*?\*\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def strip_gutenberg_boilerplate(text: str) -> str:
    """Remove Project Gutenberg header and footer license text."""
    # 1. Remove header
    start_match = START_PATTERN.search(text) or LEGACY_START_PATTERN.search(text)
    if start_match:
        text = text[start_match.end() :]

    # 2. Remove footer
    end_match = END_PATTERN.search(text)
    if end_match:
        text = text[: end_match.start()]

    return text.strip()


def clean_directory(root_dir: str | Path, in_place: bool = True, output_dir: str | Path | None = None) -> None:
    """Recursively process all .txt files in root_dir and its subdirectories."""
    root_path = Path(root_dir).resolve()
    out_root = Path(output_dir).resolve() if output_dir else None

    if not in_place and out_root is None:
        raise ValueError("Provide an 'output_dir' when 'in_place=False'.")

    txt_files = list(root_path.rglob("*.txt"))
    print(f"Found {len(txt_files)} .txt files in '{root_path}'.")

    for file_path in txt_files:
        # Read with UTF-8 (handling BOM) and fall back to Latin-1 for older files
        try:
            raw_text = file_path.read_text(encoding="utf-8-sig")
            encoding_used = "utf-8"
        except UnicodeDecodeError:
            raw_text = file_path.read_text(encoding="latin-1")
            encoding_used = "latin-1"

        cleaned_text = strip_gutenberg_boilerplate(raw_text)

        if in_place:
            target_path = file_path
        else:
            # Mirror the original subdirectory structure inside output_dir
            relative_path = file_path.relative_to(root_path)
            target_path = out_root / relative_path
            target_path.parent.mkdir(parents=True, exist_ok=True)

        target_path.write_text(cleaned_text + "\n", encoding="utf-8")
        print(f"Cleaned ({encoding_used}): {file_path.relative_to(root_path)}")


if __name__ == "__main__":
    SOURCE_FOLDER = "./GUTENBERG-authors-literary"
    CLEANED_FOLDER = "./GUTENBERG-authors-literary_cleaned"

    # Option 1: Save cleaned files to a new directory (preserves originals & folder tree)
    clean_directory(SOURCE_FOLDER, in_place=False, output_dir=CLEANED_FOLDER)

    # Option 2: Overwrite the original files directly
    # clean_directory(SOURCE_FOLDER, in_place=True)
    