"""Shared identifier check for generated dependency inventories."""

import re


def contains_identifier(text, needle):
    if needle == "runner":
        # GitHub's build account also occurs in our public crate name.
        text = re.sub(r"(?<![\w-])gpu[-_]runner(?![\w-])", "", text)
    return bool(needle and needle in text)
