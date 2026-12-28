"""Plan dinners in a loop: draft, check, improve, and then write a shopping list.

Numbers and allergens are checked with normal code. The model only judges taste
and variety, because models are bad at adding up.

python -m meal_planner.planner --people 2 --days 5 --budget 60 --allergens peanuts --pantry rice lentils
"""

import argparse
import json

from llm import ask, get_client

SCHEMA = """{"menu": [{"day": 1, "dish": "", "ingredients": [""], "calories_per_person": 0, "cost": 0.0}]}"""
COOK = "You plan simple, cheap dinners. Answer with JSON only."
FIELDS = {"day": int, "dish": str, "ingredients": list, "calories_per_person": (int, float), "cost": (int, float)}
# One allergen has many names in a list of ingredients
ALLERGENS = {
    "gluten": ["wheat", "flour", "bread", "pasta", "noodle", "spaghetti", "couscous", "barley", "rye", "bulgur"],
    "milk": ["cheese", "butter", "cream", "yoghurt", "yogurt", "parmesan", "mozzarella", "feta", "dairy"],
    "nuts": ["almond", "walnut", "hazelnut", "cashew", "pistachio", "pecan"],
    "fish": ["salmon", "tuna", "cod", "anchov", "trout"],
    "soy": ["tofu", "edamame", "miso", "tempeh"],
}
# These sound like an allergen but do not contain it
HARMLESS = {
    "milk": ["coconut milk", "coconut cream", "oat milk", "rice milk", "almond milk", "soy milk", "peanut butter",
             "almond butter", "cocoa butter", "butternut", "butter bean"],
    # Peanuts are no nuts, but whoever writes "nuts" most likely means both
    "nuts": ["coconut", "nutmeg", "butternut"],
    "gluten": ["rice noodle", "rice flour", "corn flour", "chickpea flour", "buckwheat"],
}
CRITIC = "You are a strict but fair food critic. Answer with JSON only."


def describe(params):
    return ("{people} people, {days} days, about {calories} kcal per person and dinner, at most {budget} euros "
            "in total.\nNever use: {no}.\nUse up from the pantry (costs nothing): {use}.").format(
        no=", ".join(params["allergens"]) or "no limits",
        use=", ".join(params["pantry"]) or "nothing", **params)


def draft(client, params):
    return ask(client, COOK, "Plan the dinners.\n{0}\nUse exactly this format:\n{1}".format(
        describe(params), SCHEMA), as_json=True)


def contains(text, allergen):
    """"peanuts" must also find "peanut butter", and "milk" must find cheese but not coconut milk."""
    name, text = allergen.lower(), text.lower()
    for phrase in HARMLESS.get(name, []):
        text = text.replace(phrase, " ")
    return [word for word in [name.rstrip("s"), *ALLERGENS.get(name, [])] if word in text]


def find_mistakes(plan, params):
    """Return everything that breaks a hard rule."""
    menu = plan.get("menu", [])
    mistakes = ["Dinner {0} has no valid {1}".format(number, name)
                for number, meal in enumerate(menu, 1) for name, kinds in FIELDS.items()
                if not isinstance(meal.get(name), kinds)]
    if mistakes:
        return mistakes    # without all fields the other checks would crash
    if len(menu) != params["days"]:
        mistakes.append("The plan has {0} dinners, but {1} are needed".format(len(menu), params["days"]))
    cost = sum(meal["cost"] for meal in menu)
    if cost > params["budget"]:
        mistakes.append("The plan costs {0:.2f}, which is over the budget of {1:.2f}".format(cost, params["budget"]))
    for meal in menu:
        words = " ".join(meal["ingredients"] + [meal["dish"]])
        for allergen in params["allergens"]:
            if contains(words, allergen):
                mistakes.append("Day {0} contains {1}".format(meal["day"], allergen))
        if abs(meal["calories_per_person"] - params["calories"]) > 0.25 * params["calories"]:
            mistakes.append("Day {0} has {1} kcal, too far from {2}".format(
                meal["day"], meal["calories_per_person"], params["calories"]))
    return mistakes


def get_suggestions(client, plan):
    prompt = ('Name at most three ways to make this plan tastier or more varied. '
              'Format: {{"suggestions": [""]}}\n{0}').format(json.dumps(plan))
    return ask(client, CRITIC, prompt, as_json=True).get("suggestions", [])


def revise(client, plan, params, mistakes, suggestions):
    prompt = ("Improve this plan.\n{0}\nPlan:\n{1}\nMust be fixed:\n{2}\nNice to have:\n{3}\n"
              "Keep good dinners. Use exactly this format:\n{4}").format(
        describe(params), json.dumps(plan), "\n".join(mistakes) or "nothing",
        "\n".join(suggestions) or "nothing", SCHEMA)
    return ask(client, COOK, prompt, as_json=True)


def build_plan(client, params, max_rounds=4, log=print):
    """Return a plan and the mistakes that are left (an empty list is a success)."""
    plan = draft(client, params)
    for number in range(1, max_rounds + 1):
        mistakes = find_mistakes(plan, params)
        log("Round {0}: {1}".format(number, "; ".join(mistakes) or "no mistakes"))
        # Suggestions are asked for only once, or the loop would never be content
        suggestions = get_suggestions(client, plan) if number == 1 else []
        if not mistakes and not suggestions:
            return plan, []
        better = revise(client, plan, params, mistakes, suggestions)
        # Do not trade a correct plan for a tastier one that breaks the rules
        if mistakes or not find_mistakes(better, params):
            plan = better
        else:
            return plan, []
    return plan, find_mistakes(plan, params)


def shopping_list(plan, pantry):
    at_home = {item.lower() for item in pantry}
    needed = {item.lower() for meal in plan["menu"] for item in meal["ingredients"]}
    return sorted(needed - at_home)


def main():
    parser = argparse.ArgumentParser(description="Plan dinners")
    parser.add_argument("--people", type=int, default=2)
    parser.add_argument("--days", type=int, default=5)
    parser.add_argument("--calories", type=int, default=700)
    parser.add_argument("--budget", type=float, default=60)
    parser.add_argument("--allergens", nargs="*", default=[])
    parser.add_argument("--pantry", nargs="*", default=[])
    params = vars(parser.parse_args())
    plan, mistakes = build_plan(get_client(), params)
    if mistakes:
        print("\nCould not fix:", "; ".join(mistakes))
        if any("has no valid" in mistake for mistake in mistakes):
            raise SystemExit("The plan is incomplete. Please try again.")
    for meal in plan["menu"]:
        print("Day {day}: {dish} ({calories_per_person} kcal, {cost:.2f})".format(**meal))
    print("\nShopping list:", ", ".join(shopping_list(plan, params["pantry"])))


if __name__ == "__main__":
    main()
