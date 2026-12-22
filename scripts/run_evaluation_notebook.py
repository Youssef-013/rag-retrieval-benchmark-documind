"""Execute the saved-results notebook without a Jupyter server or nbclient.

Uses the existing IPython Markdown objects, but creates no connection files.
Only run this on the trusted project notebook: its code cells are executed.
"""

import argparse
import base64
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import IPython.display
from IPython.core.formatters import DisplayFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", choices=("06_evaluation", "07_analysis", "08_generation"), default="06_evaluation")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    path = root / "notebooks" / (args.notebook + ".ipynb")
    notebook = json.loads(path.read_text(encoding="utf-8"))
    formatter = DisplayFormatter()
    namespace = {"__name__": "__main__"}
    previous = Path.cwd()
    count = 0
    try:
        os.chdir(root)
        for position, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            count += 1
            outputs = []
            buffer = io.StringIO()

            def flush():
                value = buffer.getvalue()
                if value:
                    outputs.append({"output_type": "stream", "name": "stdout", "text": value})
                    buffer.seek(0)
                    buffer.truncate(0)

            def display(*objects, **kwargs):
                flush()
                for obj in objects:
                    data, metadata = formatter.format(obj)
                    for mime, value in data.items():
                        if isinstance(value, bytes):
                            data[mime] = base64.b64encode(value).decode("ascii")
                    outputs.append({"output_type": "display_data", "data": data, "metadata": metadata})

            with patch("IPython.display.display", display), redirect_stdout(buffer):
                exec(compile("".join(cell["source"]), f"{path}:cell{position}", "exec"), namespace)
            flush()
            cell.update(execution_count=count, outputs=outputs)
        notebook["metadata"]["execution_method"] = "Sequential Python; captured stdout and Markdown; no Jupyter kernel"
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"Executed {count} code cells and saved their actual outputs: {path.name}")
    finally:
        os.chdir(previous)


if __name__ == "__main__":
    main()
