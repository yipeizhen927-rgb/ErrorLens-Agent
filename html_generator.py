import json
import re
from pathlib import Path

from report_schema import report_data

TEMPLATES = Path(__file__).with_name("templates")


def generate_html(state):
    content = {
        "DATA": json.dumps(
            report_data(state), ensure_ascii=False, allow_nan=False
        ).replace("<", r"\u003c"),
        "CSS": (TEMPLATES / "report.css").read_text(),
        "JS": (TEMPLATES / "report.js").read_text(),
    }
    return re.sub(
        r"@@(CSS|DATA|JS)@@",
        lambda match: content[match[1]],
        (TEMPLATES / "report.html").read_text(),
    )
