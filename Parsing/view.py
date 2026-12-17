import os
import json

from config import PARSED_RESUME_PATH

JSON_PATH = PARSED_RESUME_PATH

DIVIDER = "-" * 60


def load_resumes(path=JSON_PATH):
    if not os.path.isfile(path):
        raise SystemExit(f"Could not find {path}. Run the parser first.")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def show_resume_list(resumes):
    print(f"\n{'IDX':<5}{'STATUS':<10}FILENAME")
    print(DIVIDER)
    for i, r in enumerate(resumes):
        print(f"{i:<5}{r['status']:<10}{r['filename']}")
    print(DIVIDER)


def show_sections(resume):
    names = list(resume["sections"].keys())
    print(f"\nSections in {resume['filename']}:")
    for n in names:
        lines = resume["sections"][n].count("\n") + 1
        print(f"  - {n}  ({lines} lines)")
    print("\nType a section name, 'all' for every section, 'raw' for the full text,")
    print("'back' to pick another resume, or 'q' to quit.")
    return names


def print_block(title, text):
    print(f"\n{DIVIDER}\n{title}\n{DIVIDER}\n{text}\n")


def pick_section(resume, names):
    """Loop on one resume until the user goes back or quits. Returns True to quit."""
    while True:
        choice = input("\nView what? > ").strip()
        low = choice.lower()

        if low in {"q", "quit", "exit"}:
            return True
        if low in {"back", "b", ""}:
            return False
        if low == "all":
            for n in names:
                print_block(n, resume["sections"][n])
        elif low == "raw":
            print_block("RAW TEXT", resume["raw_text"])
        elif low in {"list", "ls"}:
            show_sections(resume)
        else:
            # case-insensitive match, also accepts a partial name like "exp"
            matches = [n for n in names if n.lower() == low] or [
                n for n in names if n.lower().startswith(low)
            ]
            if len(matches) == 1:
                print_block(matches[0], resume["sections"][matches[0]])
            elif len(matches) > 1:
                print("Did you mean one of:", ", ".join(matches))
            else:
                print(f"No section called '{choice}'. Type 'list' to see them.")


def main():
    resumes = load_resumes()

    if not resumes:
        raise SystemExit("parsed_resumes.json is empty.")

    while True:
        show_resume_list(resumes)
        choice = input("Resume index to view (or q to quit) > ").strip().lower()

        if choice in {"q", "quit", "exit"}:
            break

        if not choice.isdigit() or int(choice) >= len(resumes):
            print(f"Enter a number from 0 to {len(resumes) - 1}.")
            continue

        resume = resumes[int(choice)]

        if resume["status"] != "success" or not resume["sections"]:
            print(f"\n{resume['filename']} failed to parse, nothing to show.")
            continue

        names = show_sections(resume)
        if pick_section(resume, names):
            break


if __name__ == "__main__":
    main()
