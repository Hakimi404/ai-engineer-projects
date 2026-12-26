"""Write a recipe blog post as HTML from what is in the kitchen.

python -m recipe_blog.generate --have "rice, eggs, spinach" --cuisine Korean --diet vegetarian
"""

import argparse
from pathlib import Path

from llm import ask, get_client

SYSTEM = (
    "You write recipe posts for a food blog. Answer with one HTML <article> only: "
    "no Markdown, no scripts, no text around it."
)


def build_prompt(profile):
    return """Write one recipe blog post for this reader.

Diet: {diet}
Favourite cuisine: {cuisine}
Ingredients at home: {ingredients}

Structure:
- <h1> with the title
- <p> with two or three sentences about the dish
- <ul> with the ingredients and amounts, e.g. <li>200 g rice</li>
- <ol> with the steps

Rules:
- Use only the ingredients at home, plus water, salt, pepper and oil.
- Never break the diet.
- At most six steps.""".format(**profile)


def strip_fences(text):
    """Models often wrap code in ``` although they were asked not to."""
    lines = text.strip().splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines)


def find_problems(html):
    """Check the rules that can be checked without another model."""
    problems = ["missing <{0}>".format(tag) for tag in ("h1", "ul", "ol") if "<" + tag not in html]
    if "<ol" in html and html.split("<ol", 1)[1].split("</ol>", 1)[0].count("<li") > 6:
        problems.append("more than six steps")
    if "<script" in html.lower():
        problems.append("contains a script")
    return problems


def generate(client, profile):
    return strip_fences(ask(client, SYSTEM, build_prompt(profile)))


def main():
    parser = argparse.ArgumentParser(description="Write a recipe blog post")
    parser.add_argument("--have", default="rice, eggs, spinach, soy sauce, garlic", help="ingredients at home")
    parser.add_argument("--cuisine", default="Korean")
    parser.add_argument("--diet", default="vegetarian")
    parser.add_argument("--out", default="recipe.html")
    args = parser.parse_args()
    html = generate(get_client(), {"diet": args.diet, "cuisine": args.cuisine, "ingredients": args.have})
    Path(args.out).write_text(html, encoding="utf-8")
    print("Saved to", args.out)
    for problem in find_problems(html):
        print("Warning:", problem)


if __name__ == "__main__":
    main()
