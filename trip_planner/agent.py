"""The agent: a model that looks up real places and builds a plan from them."""

import json

from llm import run_tools, tool
from trip_planner.places import INTERESTS, search_guide, search_places

SYSTEM = """You plan city trips. Look up places for each interest first, and use the guide for local tips.
Use only places that a tool returned, with their exact id. Put places that are close together on the same day,
use no place twice, and plan 3 to 5 stops per day.
Answer with JSON only: {"days": [{"day": 1, "title": "", "stops": [{"id": "", "time": "morning", "tip": ""}]}]}"""
CITY = {"type": "string"}
TOOLS = [
    tool("search_places", "Find real places in a city.", city=CITY,
         interest={"type": "string", "enum": list(INTERESTS)}),
    tool("search_guide", "Search the Wikivoyage travel guide of a city.", city=CITY, question={"type": "string"}),
]


def find_mistakes(plan, known, days):
    """The model may invent places. Only ids that a tool returned are allowed."""
    mistakes = []
    if len(plan.get("days", [])) != days:
        mistakes.append("The plan must have exactly {0} days".format(days))
    seen = set()
    for day in plan.get("days", []):
        for stop in day["stops"]:
            if stop["id"] not in known:
                mistakes.append("Unknown place id: {0}".format(stop["id"]))
            elif stop["id"] in seen:
                mistakes.append("{0} is planned twice".format(known[stop["id"]]["name"]))
            seen.add(stop["id"])
    return mistakes


class TripAgent:
    def __init__(self, client, functions=None):
        self.client = client
        self.functions = functions or {"search_places": search_places, "search_guide": search_guide}
        self.messages = [{"role": "system", "content": SYSTEM}]
        self.known = {}
        self.log = []

    def _ask(self, text, days, tries=3):
        self.messages.append({"role": "user", "content": text})
        for _ in range(tries):
            answer, log = run_tools(self.client, self.messages, TOOLS, self.functions, max_rounds=12)
            self.log += log
            for call in log:
                if call["name"] == "search_places" and isinstance(call["result"], list):
                    self.known.update({place["id"]: place for place in call["result"]})
            try:
                plan = json.loads(answer.strip().removeprefix("```json").removesuffix("```"))
                mistakes = find_mistakes(plan, self.known, days)
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                mistakes = ["This is not the JSON format I asked for ({0})".format(error)]
            if not mistakes:
                return self._add_places(plan)
            self.messages.append({"role": "user", "content": "Please fix this:\n" + "\n".join(mistakes)})
        raise RuntimeError("No valid plan: " + "; ".join(mistakes))

    def _add_places(self, plan):
        for day in plan["days"]:
            day["stops"] = [{**self.known[stop["id"]], **stop} for stop in day["stops"]]
        return plan

    def plan(self, city, days, interests, notes=""):
        text = "Plan {0} days in {1}. Interests: {2}. {3}".format(days, city, ", ".join(interests), notes)
        return self._ask(text, days)

    def change(self, wish, days):
        return self._ask("Change the plan: {0}\nReturn the full plan and keep everything else.".format(wish), days)
