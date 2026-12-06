"""Render structured note content as Markdown with relative figure links."""
import re
from html import escape
from urllib.parse import quote

# The CLI runs inside pipeline/, while the web app imports from the repo root.
if __package__ == "pipeline.export":
    from ..reconstruction.document_layout import plan_page
else:
    from reconstruction.document_layout import plan_page


def uncolored_math(latex):
    # Older caches and some VLM drafts can carry their own TeX color commands.
    # Keep the grouped formula (including nested fractions) intact.
    return re.sub(r'\\(?:textcolor|color)\s*(?:\[[^\[\]]*\]\s*)?\{[^{}]*\}', '', latex)


def inline(segments):
    parts = []
    for segment in segments:
        if "latex" in segment:
            parts.append("$" + uncolored_math(segment["latex"]) + "$")
        else:
            literal = escape(segment["text"], quote=False)
            parts.append(re.sub(r"([\\`*_\[\]$#~])", r"\\\1", literal))
    return "".join(parts)


def table_markdown(item):
    rows = []
    for row in item["rows"]:
        rows.append([inline(cell).replace("|", r"\|").replace("\n", "<br>") for cell in row])
    width = max(map(len, rows), default=0)
    if not width:
        return ""
    if item.get("header") is False:
        rows.insert(0, [])
    rows.insert(1, ["---"] * width)
    return "\n".join("| " + " | ".join(row + [""] * (width - len(row))) + " |" for row in rows)


def block_markdown(item):
    kind = item["kind"]
    if kind == "heading":
        return "# " + inline(item["segments"])
    if kind == "paragraph":
        paragraph = inline(item["segments"])
        if paragraph.startswith("• "):
            return "- " + paragraph[2:]
        return paragraph
    if kind == "math":
        return "$$\n" + uncolored_math(item["latex"]) + "\n$$"
    if kind == "table":
        return table_markdown(item)
    if kind == "rule":
        return "***"
    if kind == "figure":
        return "![Figure](" + quote(item["path"]) + ")"
    raise ValueError(f"Unknown note item: {kind}")


def make_markdown(content):
    pages = []
    for page in content["pages"]:
        items = page["items"]
        if page.get("source_size") and all("layout" in item for item in items):
            plan = plan_page(items, page["source_size"], content.get("column_mode", "stacked"))
            items = [items[entry["index"]] for band in plan for column in band["columns"] for entry in column["entries"]]
        pages.append("\n\n".join(filter(None, map(block_markdown, items))))
    return "\n\n---\n\n".join(pages) + "\n"
