"""Free data for trips: OpenStreetMap places and Wikivoyage guides. No key needed."""

import math
import time

import requests
from sklearn.feature_extraction.text import TfidfVectorizer

HEADERS = {"User-Agent": "trip-planner-learning-project/1.0"}
OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]
INTERESTS = {
    "history": ['"historic"~"castle|monument|ruins|city_gate"', '"tourism"="museum"'],
    "art": ['"tourism"~"gallery|artwork"', '"amenity"="theatre"'],
    "nature": ['"leisure"~"park|garden|nature_reserve"', '"natural"="beach"'],
    "food": ['"amenity"~"restaurant|cafe"', '"amenity"="marketplace"'],
    "views": ['"tourism"="viewpoint"'],
}


def _request(method, urls, **options):
    """Try every address up to two times, because the free servers are often busy."""
    error = None
    for attempt in range(2):
        for url in urls:
            try:
                response = requests.request(method, url, headers=HEADERS, timeout=40, **options)
                response.raise_for_status()
                return response.json()
            except (requests.RequestException, ValueError) as problem:
                error = problem
        time.sleep(2 * (attempt + 1))
    raise RuntimeError("The service did not answer: {0}".format(error))


def geocode(city):
    found = _request("GET", ["https://nominatim.openstreetmap.org/search"],
                     params={"q": city, "format": "json", "limit": 1})
    if not found:
        raise ValueError("Unknown place: " + city)
    return float(found[0]["lat"]), float(found[0]["lon"])


def distance_km(stops):
    """Length of a day's route in a straight line from stop to stop. The real way is always longer."""
    total = 0
    for a, b in zip(stops, stops[1:]):
        lat_a, lat_b = math.radians(a["lat"]), math.radians(b["lat"])
        half = (math.sin((lat_b - lat_a) / 2) ** 2
                + math.cos(lat_a) * math.cos(lat_b) * math.sin(math.radians(b["lon"] - a["lon"]) / 2) ** 2)
        total += 2 * 6371 * math.asin(math.sqrt(half))
    return total


def build_query(lat, lon, interest, radius, limit):
    parts = "".join('nwr[{0}]["name"](around:{1},{2},{3});'.format(rule, radius, lat, lon)
                    for rule in INTERESTS[interest])
    return "[out:json][timeout:30];({0});out center {1};".format(parts, limit)


def read_places(data, interest):
    places = {}
    for item in data["elements"]:
        point = item if "lat" in item else item.get("center")
        if point:
            name = item["tags"]["name"]
            # The same place is often stored twice, as a point and as a building
            places.setdefault(name, {"id": "{0}{1}".format(item["type"][0], item["id"]), "name": name,
                                     "interest": interest, "lat": point["lat"], "lon": point["lon"]})
    return list(places.values())


def search_places(city, interest, radius=5000, limit=25):
    if interest not in INTERESTS:
        raise ValueError("Unknown interest. Use one of: " + ", ".join(INTERESTS))
    lat, lon = geocode(city)
    return read_places(_request("POST", OVERPASS, data={"data": build_query(lat, lon, interest, radius, limit)}),
                       interest)


def load_guide(city):
    data = _request("GET", ["https://en.wikivoyage.org/w/api.php"], params={
        "action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1, "format": "json", "titles": city})
    return next(iter(data["query"]["pages"].values())).get("extract", "")


def split_text(text, size=900):
    """Join paragraphs to pieces of at most `size` characters (a longer paragraph is cut)."""
    pieces, current = [], ""
    for paragraph in (p.strip() for p in text.split("\n") if p.strip()):
        if current and len(current) + len(paragraph) + 1 > size:
            pieces.append(current)
            current = ""
        current = (current + "\n" + paragraph).strip()
        while len(current) > size:
            pieces.append(current[:size])
            current = current[size:]
    return pieces + [current] if current else pieces


def search_text(text, question, count=3):
    """The pieces of a text that share the most important words with the question."""
    pieces = split_text(text)
    if not pieces:
        return []
    vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    scores = (vectorizer.fit_transform(pieces) @ vectorizer.transform([question]).T).toarray().ravel()
    return [pieces[i] for i in scores.argsort()[::-1][:count] if scores[i] > 0]


def search_guide(city, question):
    return search_text(load_guide(city), question)
