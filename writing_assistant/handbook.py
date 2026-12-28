"""The handbook's sections as text files, and the functions the model may call."""

import json
import re
from pathlib import Path

from llm import tool


class Handbook:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def _path(self, name):
        # The name comes from a model, so it must never point outside the folder
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,60}", name):
            raise ValueError("Use only small letters, digits, - and _ in a section name")
        return self.folder / (name + ".md")

    def list_sections(self):
        return sorted(path.stem for path in self.folder.glob("*.md"))

    def read_section(self, name):
        return self._path(name).read_text(encoding="utf-8")

    def write_section(self, name, text):
        path = self._path(name)
        action = "updated" if path.exists() else "created"
        self._keep_old_text(path)
        path.write_text(text, encoding="utf-8")
        return "{0} {1}".format(action, name)

    def delete_section(self, name):
        path = self._path(name)
        self._keep_old_text(path)
        path.unlink()
        return "deleted " + name

    def _keep_old_text(self, path):
        if path.exists():
            path.with_suffix(".old").write_text(path.read_text(encoding="utf-8"), encoding="utf-8")

    def undo(self, name):
        """Bring back the text before the last change. A second undo takes the first one back."""
        path = self._path(name)
        old = path.with_suffix(".old")
        if not old.exists():
            raise ValueError("There is no older text of " + name)
        self.write_section(name, old.read_text(encoding="utf-8"))
        return "restored " + name

    def find_person(self, job_title):
        people = json.loads((self.folder / "people.json").read_text(encoding="utf-8"))
        return [p for p in people if job_title.lower() in p["job"].lower()]

    def functions(self):
        return {name: getattr(self, name) for name in
                ("list_sections", "read_section", "write_section", "delete_section", "undo", "find_person")}


NAME = {"type": "string", "description": "Section name, e.g. vacation-days"}
TOOLS = [
    tool("list_sections", "List all sections of the handbook."),
    tool("read_section", "Read one section.", name=NAME),
    tool("write_section", "Create a section or replace its whole text.", name=NAME,
         text={"type": "string", "description": "The full new text in Markdown"}),
    tool("delete_section", "Delete a section. Only when the user clearly asked for it.", name=NAME),
    tool("undo", "Bring back the text of a section before the last change or deletion.", name=NAME),
    tool("find_person", "Look up colleagues by job title.", job_title={"type": "string"}),
]
