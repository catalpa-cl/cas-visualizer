from __future__ import annotations

from io import BytesIO
from typing import TYPE_CHECKING

from cas_visualizer.render._segments import check_style, require_no_overlap, split_segments

if TYPE_CHECKING:
    from cas_visualizer.span import SpanView

# Word only offers a fixed highlight palette (names of WD_COLOR_INDEX members)
HIGHLIGHT_COLORS = {
    "yellow": "YELLOW",
    "lightyellow": "YELLOW",
    "orange": "DARK_YELLOW",
    "orangered": "RED",
    "red": "RED",
    "darkred": "DARK_RED",
    "lightgreen": "BRIGHT_GREEN",
    "palegreen": "BRIGHT_GREEN",
    "green": "GREEN",
    "mediumseagreen": "GREEN",
    "turquoise": "TURQUOISE",
    "paleturquoise": "TURQUOISE",
    "skyblue": "TURQUOISE",
    "steelblue": "BLUE",
    "blue": "BLUE",
    "plum": "PINK",
    "pink": "PINK",
    "violet": "VIOLET",
    "mediumpurple": "VIOLET",
    "silver": "GRAY_25",
    "gray": "GRAY_50",
    "black": "BLACK",
    "navajowhite": "DARK_YELLOW",
    "rosybrown": "DARK_RED",
    "lightblue": "TURQUOISE",
}

# Black text cannot be read on these
DARK_HIGHLIGHTS = {"BLACK", "BLUE", "DARK_RED", "GREEN", "VIOLET"}

RGB_COLORS = {
    "lightgreen": "90EE90",
    "orangered": "FF4500",
    "orange": "FFA500",
    "plum": "DDA0DD",
    "palegreen": "98FB98",
    "mediumseagreen": "3CB371",
    "steelblue": "4682B4",
    "skyblue": "87CEEB",
    "navajowhite": "FFDEAD",
    "mediumpurple": "9370DB",
    "rosybrown": "BC8F8F",
    "silver": "C0C0C0",
    "gray": "808080",
    "paleturquoise": "AFEEEE",
    "blue": "0000FF",
    "red": "FF0000",
    "green": "008000",
    "yellow": "FFFF00",
    "violet": "EE82EE",
    "pink": "FFC0CB",
    "turquoise": "40E0D0",
    "black": "000000",
    "lightblue": "ADD8E6",
}


def render_span_docx(
    view: SpanView,
    *,
    style: str = "highlight",
    allow_overlap: bool = False,
) -> bytes:
    """
    Render spans as a Word document. Labels are not shown.

    - style: 'highlight' uses the closest color of Word's highlight palette (yellow if the color
      is unknown), 'underline' underlines the text and sets its color
    - allow_overlap: with 'highlight', draw overlapping spans instead of raising; the innermost
      span determines the color
    """
    from docx import Document
    from docx.enum.text import WD_COLOR_INDEX
    from docx.shared import RGBColor

    check_style(style)
    segments = split_segments(view)
    if style == "highlight" and not allow_overlap:
        require_no_overlap(segments)

    document = Document()
    paragraph = document.add_paragraph()
    for segment in segments:
        run = paragraph.add_run(view.text[segment.begin : segment.end])
        if not segment.active:
            continue
        color = (segment.active[-1].color or "").lower()
        if style == "highlight":
            highlight = HIGHLIGHT_COLORS.get(color, "YELLOW")
            run.font.highlight_color = WD_COLOR_INDEX[highlight]
            if highlight in DARK_HIGHLIGHTS:
                run.font.color.rgb = RGBColor(255, 255, 255)
        else:
            run.font.underline = True
            if color in RGB_COLORS:
                run.font.color.rgb = RGBColor.from_string(RGB_COLORS[color])

    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()
