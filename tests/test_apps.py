"""Open the Streamlit apps without a browser and use them with prepared answers."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

import llm
from tests.fakes import FakeClient, call
from tests.test_llm_apps import PLACES, trip

ROOT = Path(__file__).parent.parent


def open_app(path):
    app = AppTest.from_file(str(ROOT / path), default_timeout=60).run()
    assert not app.exception
    return app


def test_writing_assistant_answers_and_shows_its_steps(monkeypatch):
    client = FakeClient([call("find_person", job_title="it")], "Tomasz is in IT Support.")
    monkeypatch.setattr(llm, "get_client", lambda: client)
    app = open_app("writing_assistant/app.py").chat_input[0].set_value("Who works in IT?").run()
    assert not app.exception
    assert app.chat_message[1].markdown[-1].value == "Tomasz is in IT Support."
    assert "Tomasz Brandt" in client.requests[1]["messages"][-1]["content"]


def test_trip_planner_plans_and_changes(monkeypatch):
    from trip_planner import places

    client = FakeClient([call("search_places", city="Lisbon", interest="history")], trip("n1"), trip("n2"))
    monkeypatch.setattr(llm, "get_client", lambda: client)
    monkeypatch.setattr(places, "search_places", lambda city, interest: PLACES)
    app = open_app("trip_planner/app.py")
    app.slider[0].set_value(1)
    app.button[0].click().run()
    assert not app.exception and any("Castle" in m.value for m in app.markdown)
    app.chat_input[0].set_value("no castles").run()
    assert not app.exception and any("Museum" in m.value for m in app.markdown)


def test_trip_planner_shows_errors_instead_of_crashing(monkeypatch):
    monkeypatch.setattr(llm, "get_client", lambda: FakeClient("no", "no", "no"))
    app = open_app("trip_planner/app.py")
    app.button[0].click().run()
    assert not app.exception and "No valid plan" in app.error[0].value


def test_image_dashboard_opens():
    assert open_app("image_dashboard/app.py").title[0].value == "Image classifier"
