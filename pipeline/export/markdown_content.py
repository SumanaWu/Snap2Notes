"""Render structured note content as Markdown with relative figure links."""
import re
from html import escape
from urllib.parse import quote

# The CLI runs inside pipeline/, while the web app imports from the repo root.
if __package__ == "pipeline.export":
    from ..reconstruction.document_layout import plan_page
    from .note_ir import arrow_marks, segment_style, upgrade, with_arrow_glyphs
else:
    from reconstruction.document_layout import plan_page
    from export.note_ir import arrow_marks, segment_style, upgrade, with_arrow_glyphs


def uncolored_math(latex):
    # Older caches and some VLM drafts can carry their own TeX color commands.
    # Keep the grouped formula (including nested fractions) intact.
    return re.sub(r'\\(?:textcolor|color)\s*(?:\[[^\[\]]*\]\s*)?\{[^{}]*\}', '', latex)


def styled_markdown(body, style):
    """Bold as Markdown; colour, highlight, underline, strike and box as inline HTML."""
    if not style:
        return body
    stripped = body.strip()
    if not stripped:
        return body
    lead, trail = body[:len(body) - len(body.lstrip())], body[len(body.rstrip()):]
    body = stripped
    if style.get("bold"):
        body = "**" + body + "**"
    css = []
    if style.get("color"):
        css.append("color:#" + style["color"])
    if style.get("highlight"):
        css.append("background-color:#" + style["highlight"])
    lines = [name for key, name in (("underline", "underline"), ("strike", "line-through")) if style.get(key)]
    if lines:
        css.append("text-decoration:" + " ".join(lines))
    if style.get("box"):
        css.append("border:1px solid #" + style["box"]["color"] + ";padding:0 2px")
    if css:
        body = '<span style="' + ";".join(css) + '">' + body + "</span>"
    return lead + body + trail


def inline(segments, item=None):
    parts = []
    for segment in segments:
        if "latex" in segment:
            body = "$" + uncolored_math(segment["latex"]) + "$"
        else:
            literal = escape(segment["text"], quote=False)
            body = re.sub(r"([\\`*_\[\]$#~])", r"\\\1", literal)
        parts.append(styled_markdown(body, segment_style(segment, item)))
    return "".join(parts)


def table_markdown(item):
    rows = []
    for row in item["rows"]:
        rows.append([inline(cell, item).replace("|", r"\|").replace("\n", "<br>") for cell in row])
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
        return "# " + inline(item["segments"], {**item, "style": {k: v for k, v in (item.get("style") or {}).items() if k != "bold"}})
    if kind == "paragraph":
        paragraph = inline(item["segments"], item)
        if paragraph.startswith("• "):
            return "- " + paragraph[2:]
        return paragraph
    if kind == "margin_note":
        return "<small>" + inline(item["segments"], item) + "</small>"
    if kind == "math":
        math = "$$\n" + uncolored_math(item["latex"]) + "\n$$"
        style = item.get("style") or {}
        css = [("color:#" + style["color"]) if style.get("color") else "",
               ("border:1px solid #" + style["box"]["color"]) if style.get("box") and not style["box"].get("part") else "",
               ("background-color:#" + style["highlight"]) if style.get("highlight") else ""]
        css = ";".join(filter(None, css))
        return '<div style="' + css + '">\n\n' + math + "\n\n</div>" if css else math
    if kind == "table":
        return table_markdown(item)
    if kind == "rule":
        return "***"
    if kind == "figure":
        return "![Figure](" + quote(item["path"]) + ")"
    if kind == "diagram":
        # The redrawn figure as PNG (every Markdown viewer shows it); SVG and the crop sit beside it.
        return "![Diagram](" + quote(item["path"]) + ")"
    raise ValueError(f"Unknown note item: {kind}")


def make_markdown(content):
    content = upgrade(content)
    pages = []
    for page in content["pages"]:
        marks = arrow_marks(page)
        items = [with_arrow_glyphs(item, marks.get(index, ([], []))) for index, item in enumerate(page["items"])]
        if page.get("source_size") and all("layout" in item for item in items):
            plan = plan_page(items, page["source_size"], content.get("column_mode", "stacked"))
            items = [items[entry["index"]] for band in plan for column in band["columns"] for entry in column["entries"]]
        pages.append("\n\n".join(filter(None, map(block_markdown, items))))
    return "\n\n---\n\n".join(pages) + "\n"
