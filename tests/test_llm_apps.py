import json

import pytest

from llm import ask, run_tools
from meal_planner.planner import build_plan, contains, find_mistakes, shopping_list
from recipe_blog.generate import find_problems, generate
from tests.fakes import FakeClient, call
from trip_planner.agent import TripAgent
from trip_planner.places import build_query, distance_km, read_places, search_text, split_text
from writing_assistant.handbook import TOOLS, Handbook

PARAMS = {"people": 2, "days": 1, "calories": 700, "budget": 10, "allergens": ["peanuts"], "pantry": ["Rice"]}


def meal(**changes):
    return {"menu": [{"day": 1, "dish": "Fried rice", "ingredients": ["rice", "eggs"],
                      "calories_per_person": 700, "cost": 5.0, **changes}]}


def test_broken_json_is_asked_for_again():
    client = FakeClient('{"menu": [', "[1, 2]", {"menu": []})
    assert ask(client, "", "", as_json=True) == {"menu": []}
    with pytest.raises(RuntimeError):
        ask(FakeClient("no", "no", "no"), "", "", as_json=True)


def test_recipe_is_cleaned_and_uses_the_profile():
    client = FakeClient("```html\n<article><h1>A</h1><ul></ul><ol><li>x</li></ol></article>\n```")
    html = generate(client, {"diet": "vegan", "cuisine": "Thai", "ingredients": "tofu"})
    assert html.startswith("<article>") and html.endswith("</article>")
    assert "tofu" in client.requests[0]["messages"][1]["content"]
    assert find_problems(html) == []


def test_recipe_problems():
    assert find_problems("<h1>A</h1><ul></ul><ol>" + "<li>x</li>" * 7 + "</ol>") == ["more than six steps"]
    assert "missing <ol>" in find_problems("<h1>A</h1><ul></ul>")


@pytest.mark.parametrize("changes, text", [
    ({"cost": 12}, "over the budget"), ({"ingredients": ["peanut butter"]}, "peanuts"),
    ({"calories_per_person": 300}, "too far")])
def test_meal_mistakes_are_found(changes, text):
    assert text in find_mistakes(meal(**changes), PARAMS)[0]


@pytest.mark.parametrize("allergen, ingredient", [("milk", "Parmesan"), ("gluten", "spaghetti"), ("nuts", "Almonds")])
def test_other_names_of_an_allergen_are_found(allergen, ingredient):
    params = {**PARAMS, "allergens": [allergen]}
    assert find_mistakes(meal(ingredients=[ingredient]), params) == ["Day 1 contains " + allergen]
    assert find_mistakes(meal(), params) == []


@pytest.mark.parametrize("allergen, ingredient, found", [
    ("milk", "coconut milk", False), ("milk", "Peanut butter", False), ("milk", "butternut squash", False),
    ("milk", "coconut milk and butter", True), ("nuts", "nutmeg", False), ("nuts", "coconut", False),
    ("nuts", "mixed nuts", True), ("nuts", "peanuts", True), ("gluten", "rice noodles", False), ("gluten", "egg noodles", True)])
def test_harmless_ingredients_are_allowed(allergen, ingredient, found):
    assert bool(contains(ingredient, allergen)) is found


def test_planner_repeats_until_the_plan_is_correct():
    client = FakeClient(meal(cost=20), {"suggestions": []}, meal(cost=15), meal(cost=8))
    plan, mistakes = build_plan(client, PARAMS, log=lambda text: None)
    assert mistakes == [] and plan["menu"][0]["cost"] == 8


def test_incomplete_plan_goes_back_to_the_model():
    client = FakeClient(meal(cost="cheap"), {"suggestions": []}, meal())
    assert build_plan(client, PARAMS, log=lambda text: None) == (meal(), [])
    assert "Dinner 1 has no valid cost" in client.requests[-1]["messages"][1]["content"]


def test_planner_keeps_a_correct_plan_when_the_new_one_is_worse():
    client = FakeClient(meal(), {"suggestions": ["More spice"]}, meal(cost=99))
    plan, mistakes = build_plan(client, PARAMS, log=lambda text: None)
    assert mistakes == [] and plan["menu"][0]["cost"] == 5


def test_planner_reports_what_it_could_not_fix():
    client = FakeClient(meal(cost=20), {"suggestions": []}, *[meal(cost=20)] * 4)
    assert "over the budget" in build_plan(client, PARAMS, log=lambda text: None)[1][0]


def test_shopping_list_leaves_out_the_pantry():
    assert shopping_list(meal(), ["Rice"]) == ["eggs"]


def test_handbook_tools(tmp_path):
    book = Handbook(tmp_path)
    client = FakeClient([call("write_section", name="pets", text="Dogs are fine.")],
                        [call("read_section", name="../secret")], "Done.")
    answer, log = run_tools(client, [], TOOLS, book.functions())
    assert answer == "Done." and book.read_section("pets") == "Dogs are fine."
    assert "error" in log[1]["result"]  # The model may not leave the folder


def test_handbook_can_undo_a_change_and_a_deletion(tmp_path):
    book = Handbook(tmp_path)
    book.write_section("pets", "Dogs are fine.")
    with pytest.raises(ValueError):
        book.undo("pets")
    book.write_section("pets", "No pets.")
    book.undo("pets")
    assert book.read_section("pets") == "Dogs are fine."
    book.undo("pets")
    assert book.read_section("pets") == "No pets."
    book.delete_section("pets")
    assert book.list_sections() == []
    book.undo("pets")
    assert book.read_section("pets") == "No pets."


def test_every_handbook_function_is_described_for_the_model(tmp_path):
    assert {t["function"]["name"] for t in TOOLS} == set(Handbook(tmp_path).functions())


def test_run_tools_stops_after_too_many_rounds():
    client = FakeClient(*[[call("list_sections")]] * 3)
    with pytest.raises(RuntimeError):
        run_tools(client, [], TOOLS, {"list_sections": lambda: []}, max_rounds=3)


PLACES = [{"id": "n1", "name": "Castle", "interest": "history", "lat": 1.0, "lon": 2.0},
          {"id": "n2", "name": "Museum", "interest": "history", "lat": 1.1, "lon": 2.1}]


def trip(*ids):
    stops = [{"id": i, "time": "morning", "tip": "Go"} for i in ids]
    return {"days": [{"day": 1, "title": "Old town", "stops": stops}]}


def test_agent_refuses_invented_places():
    client = FakeClient([call("search_places", city="X", interest="history")], trip("n1", "n999"), trip("n1", "n2"))
    agent = TripAgent(client, {"search_places": lambda city, interest: PLACES})
    plan = agent.plan("X", 1, ["history"])
    assert [s["name"] for s in plan["days"][0]["stops"]] == ["Castle", "Museum"]
    assert "n999" in client.requests[-1]["messages"][-1]["content"]


def test_agent_changes_a_plan_and_remembers_the_places():
    client = FakeClient([call("search_places", city="X", interest="history")], trip("n1"), trip("n2"))
    agent = TripAgent(client, {"search_places": lambda city, interest: PLACES})
    agent.plan("X", 1, ["history"])
    assert agent.change("no castles", 1)["days"][0]["stops"][0]["name"] == "Museum"


def test_agent_survives_answers_that_are_not_json():
    client = FakeClient("Sure!", "Sorry", json.dumps([1]))
    with pytest.raises(RuntimeError):
        TripAgent(client, {}).plan("X", 1, ["history"])


def test_places_are_read_without_duplicates():
    data = {"elements": [{"type": "node", "id": 1, "lat": 1, "lon": 2, "tags": {"name": "A"}},
                         {"type": "way", "id": 2, "center": {"lat": 1, "lon": 2}, "tags": {"name": "A"}},
                         {"type": "relation", "id": 3, "tags": {"name": "B"}}]}
    assert [p["id"] for p in read_places(data, "art")] == ["n1"]
    assert "around:500,1,2" in build_query(1, 2, "history", 500, 10)


def test_distance_of_a_day():
    hamburg, berlin = {"lat": 53.55, "lon": 9.99}, {"lat": 52.52, "lon": 13.40}
    assert distance_km([hamburg, berlin]) == pytest.approx(255, abs=2)
    assert distance_km([hamburg, berlin, hamburg]) == pytest.approx(2 * distance_km([hamburg, berlin]))
    assert distance_km([hamburg]) == 0


def test_guide_search():
    text = "The tram 28 is crowded.\n" + "Beaches are west of the city. " * 40
    assert all(len(piece) <= 900 for piece in split_text(text))
    assert "tram" in search_text(text, "tram tickets", count=1)[0]
    assert search_text("", "tram") == [] and search_text(text, "volcano") == []
