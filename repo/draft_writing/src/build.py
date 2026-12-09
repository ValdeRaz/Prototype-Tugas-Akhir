import argparse
import json
import subprocess
import sys
from pathlib import Path

import pypdfium2


def run(command, cwd):
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        print(result.stdout[-3000:])
        sys.exit(result.returncode)


def report(pdf):
    document = pypdfium2.PdfDocument(pdf)
    texts = [page.get_textpage().get_text_range() for page in document]
    references = [i + 1 for i, text in enumerate(texts) if "REFERENCES" in text]
    print(f"pages: {len(texts)}, references on page: {references[0] if references else '-'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/build.json")
    parser.add_argument("--main", help="build this .tex file instead of the one in the config")
    args = parser.parse_args()
    base = Path(__file__).resolve().parent.parent
    cfg = json.loads((base / args.config).read_text(encoding="utf-8-sig"))
    out = (base / cfg["root"] / cfg["build_dir"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = (base / cfg["root"] / cfg["source_dir"]).resolve()
    main_file = Path(args.main or cfg["main"])

    pdflatex = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={out}", main_file.name]
    run(pdflatex, source)
    run(["bibtex", str(out / main_file.stem)], source)
    run(pdflatex, source)
    run(pdflatex, source)
    pdf = out / main_file.with_suffix(".pdf").name
    print(pdf)
    report(pdf)


if __name__ == "__main__":
    main()
