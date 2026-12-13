"""Use the assistant from the terminal.

    uv run python -m contract_rag.cli search  contract.pdf "termination notice"     free
    uv run python -m contract_rag.cli ask     contract.pdf "Which law governs?"     needs your key
    uv run python -m contract_rag.cli extract contract.pdf --out clauses.json       needs your key
"""
import argparse
import json
import sys
from pathlib import Path

from . import llm
from .chunking import chunk
from .data import load
from .documents import read_text
from .retrieval import Index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["search", "ask", "extract"])
    parser.add_argument("file", type=Path)
    parser.add_argument("question", nargs="?", default="")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command != "extract" and not args.question:
        parser.error("give a question")

    try:
        index = Index(chunk(read_text(args.file.name, args.file.read_bytes()), args.file.stem))
        if args.command == "search":
            for c in index.search(args.question, 5):
                print(f"\n--- chunk {c.id} | {c.section or 'preamble'}\n{c.text}")
        elif args.command == "ask":
            reply = llm.answer(index, args.question)
            print(reply["answer"])
            for c in reply["citations"]:
                print(f'\n  [{c["section"] or "preamble"}, characters {c["start"]}-{c["end"]}]\n  "{c["quote"]}"')
        else:
            results = llm.extract_all(index, load()[1])
            text = json.dumps(results, indent=2)
            args.out.write_text(text) if args.out else print(text)
    except (llm.MissingKey, ValueError, OSError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
