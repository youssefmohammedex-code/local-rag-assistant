"""The web app's server (rag.web), with a fake model: answers, conversations, the library, and who may ask."""

import dataclasses
import json
import re
import threading
import time
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from rag.citations import check_citations
from rag.conversations import MAX_TITLE
from rag.loaders import SUPPORTED_SUFFIXES
from rag.web.markup import answer_html, document_html
from rag.web.server import _KINDS, STATIC, book_name, create_app, serve

PAGE = {"x-docchat": "1"}  # the header the page sends
ASK = {"mode": "detailed", "retrieval": "hybrid"}


class FakeLLM:
    """Gives the prepared answers in turn. `hold`: waits for this event after the first word of each."""

    def __init__(self, *answers, hold=None):
        self.answers, self.hold, self.started = list(answers), hold, threading.Event()

    def chat(self, **request):
        first, _, rest = self.answers.pop(0).partition(" ")
        yield {"message": {"content": first}, "done": False}
        self.started.set()
        if self.hold:
            self.hold.wait(10)
        yield {"message": {"content": f" {rest}" if rest else ""}, "done": True}


@pytest.fixture
def web(pipeline, monkeypatch):
    """The server on a library of one document; call it with the model's answers in turn."""
    (pipeline.settings.docs_dir / "Hut.md").write_text("# Hut\n\n## Sleeping\nThere are 40 beds in the hut.\n\n## Meals\nThere is no lunch.\n", encoding="utf-8")
    pipeline.settings = dataclasses.replace(pipeline.settings, second_search=False)
    monkeypatch.setattr(pipeline, "installed_models", lambda: [pipeline.settings.llm_model], raising=False)

    def start(*answers, ingest=True, hold=None):
        if ingest:
            pipeline.ingest()
        pipeline._llm = FakeLLM(*answers, hold=hold)
        return TestClient(create_app(pipeline), base_url="http://localhost:8500", headers=PAGE)
    return start


def ask(client, question, **more):
    response = client.post("/api/ask", json={"question": question, **ASK, **more})
    assert response.status_code == 200, response.text
    return [json.loads(line) for line in response.text.splitlines()]



# ---------- answers and conversations ----------

def test_an_answer_comes_with_the_sentence_that_proves_it(web):
    messages = ask(web("There are 40 beds in the hut [1]."), "How many beds are there?")
    kinds = [m["kind"] for m in messages]
    assert kinds[0] == "started" and "reading" in kinds and kinds[-1] == "done"
    reading = next(m for m in messages if m["kind"] == "reading")
    assert reading["documents"][0]["title"] == "Hut" and reading["documents"][0]["source"] == "Hut.md"
    assert 1 <= len(reading["best"]) <= 2 and all(p["source"] == "Hut.md" and p["html"] and not p["marks"] for p in reading["best"])  # to read meanwhile
    turn = messages[-1]["turn"]
    n = turn["cited"][0]["n"]  # a wrong number is corrected, so it can differ from the model's
    assert f'<a class="cite" href="#t0-{n}">{n}</a>' in turn["html"]
    assert turn["cited"][0]["marks"] == ["There are 40 beds in the hut."] and turn["cited"][0]["section"] == "Hut > Sleeping"
    assert turn["good"] and turn["issues"] == [] and turn["verdict"]


def test_a_conversation_is_saved_and_a_follow_up_belongs_to_it(web):
    client = web("There are 40 beds [1].", "What about lunch in the hut?", "There is no lunch [1].")
    first = ask(client, "How many beds are there?")
    name = first[0]["conversation"]
    second = ask(client, "And lunch?", conversation=name)
    assert {"kind": "understood", "text": "What about lunch in the hut?"} in second
    assert second[-1]["turn"]["name"] == "t1" and second[-1]["turn"]["searched"] == "What about lunch in the hut?"
    turns = client.get(f"/api/conversations/{name}").json()["turns"]
    assert [t["question"] for t in turns] == ["How many beds are there?", "And lunch?"]
    assert turns == [first[-1]["turn"], second[-1]["turn"]]
    assert [c["title"] for c in client.get("/api/state").json()["conversations"]] == ["How many beds are there?"]
    client.delete(f"/api/conversations/{name}")
    assert client.get("/api/state").json()["conversations"] == [] and client.get(f"/api/conversations/{name}").json()["turns"] == []


def test_a_conversation_knows_the_documents_that_prove_it(web):
    client = web("There are 40 beds in the hut [1].", "Tractors are repaired behind the old barn [1].")

    def books():
        return [c["books"] for c in client.get("/api/state").json()["conversations"]]

    messages = ask(client, "How many beds are there?")
    name = messages[0]["conversation"]
    assert messages[-1]["turn"]["books"] == ["Hut.md"]
    assert books() == [["Hut.md"]] and books() == [["Hut.md"]]
    ask(client, "How many beds are there?", conversation=name, fresh=True)  # the new answer says something the document doesn't
    assert books() == [[]]
    client.delete(f"/api/conversations/{name}")
    assert books() == []


def test_the_same_question_gets_the_saved_answer_until_a_new_one_is_wanted(web):
    client = web("There are 40 beds [1].", "The hut has 40 beds [1].")
    ask(client, "How many beds are there?")
    again = ask(client, "How many beds are there?")
    assert again[-1]["turn"]["saved"] and "There are 40 beds" in again[-1]["turn"]["html"]
    name = again[0]["conversation"]
    fresh = ask(client, "How many beds are there?", conversation=name, fresh=True)
    assert "The hut has 40 beds" in fresh[-1]["turn"]["html"] and not fresh[-1]["turn"]["saved"]
    assert [t["html"] for t in client.get(f"/api/conversations/{name}").json()["turns"]] == [fresh[-1]["turn"]["html"]]  # in place of the old one


def test_a_refusal_shows_no_proof(web):
    turn = ask(web("The passages do not mention a price [1, 2]."), "What does a night cost?")[-1]["turn"]
    assert turn["cited"] == [] and turn["verdict"] == "" and turn["others"] and "cite" not in turn["html"]


def test_an_error_is_explained_and_the_next_question_works(web, pipeline, monkeypatch):
    client = web("There are 40 beds [1].")
    working = pipeline.retrieve

    def broken(*args, **kwargs):
        raise ConnectionError
    monkeypatch.setattr(pipeline, "retrieve", broken)
    assert "Can't reach Ollama" in ask(client, "How many beds are there?")[-1]["text"]
    monkeypatch.setattr(pipeline, "retrieve", working)
    assert ask(client, "How many beds are there?")[-1]["kind"] == "done"


def test_one_answer_at_a_time_and_stop_ends_it(web):
    hold = threading.Event()
    client = web("There are 40 beds [1].", "There are 40 beds [1].", hold=hold)
    chat = client.app.state.chat
    messages: list = []
    writing = threading.Thread(target=lambda: messages.extend(ask(client, "How many beds are there?")))
    writing.start()
    assert chat.pipeline._llm.started.wait(10)
    assert client.get("/api/state").json()["writing"]["question"] == "How many beds are there?"
    busy = client.post("/api/ask", json={"question": "And lunch?", **ASK})
    assert busy.status_code == 409 and "still being written" in busy.json()["error"]
    assert client.post("/api/index", json={}).json()["messages"][0]["kind"] == "warning"
    client.post("/api/stop")
    assert client.get("/api/state").json()["writing"] is None
    hold.set()
    writing.join(10)
    assert messages[-1]["kind"] != "done" and client.get("/api/state").json()["conversations"] == []
    assert ask(client, "How many beds are there?")[-1]["kind"] == "done"


def test_a_second_stop_cancels_the_question_that_waits_for_the_first(web):
    hold = threading.Event()
    client = web("There are 40 beds [1].", hold=hold)
    chat = client.app.state.chat
    out: list = []
    first = threading.Thread(target=lambda: ask(client, "How many beds are there?"))
    first.start()
    assert chat.pipeline._llm.started.wait(10)
    client.post("/api/stop")
    second = threading.Thread(target=lambda: out.extend(ask(client, "And lunch?")))
    second.start()
    time.sleep(0.3)  # it waits for the first by now
    client.post("/api/stop")
    hold.set()
    first.join(10)
    second.join(10)
    assert [m["kind"] for m in out] == ["started"] and not chat.busy.locked()


def test_a_wrong_request_is_refused(web):
    client = web()
    for wrong in ({"question": " "}, {"mode": "long"}, {"retrieval": "x"}, {"top_k": 0}, {"top_k": 21}, {"top_k": True}, {"top_k": "5"}):
        assert client.post("/api/ask", json={"question": "Beds?", **ASK, **wrong}).status_code == 400, wrong
    assert client.post("/api/ask", content=b"[1]").status_code == 400
    assert client.post("/api/ask", json={"question": "x" * 1_100_000, **ASK}).status_code == 400


def test_a_long_question_names_the_conversation_briefly(web):
    client = web("There are 40 beds [1].")
    ask(client, "How many beds are there " + "in the hut " * 20 + "?")
    title = client.get("/api/state").json()["conversations"][0]["title"]
    assert title.startswith("How many beds are there in the hut") and title.endswith("…") and len(title) <= MAX_TITLE + 1


# ---------- the library ----------

def test_the_library_and_a_document(web):
    client = web()
    state = client.get("/api/state").json()
    assert state["library"] == [{"source": "Hut.md", "name": "Hut", "passages": state["library"][0]["passages"], "kind": "Notes"}]
    assert state["pending"] == 0 and state["starters"][0]["source"] == "Hut.md" and state["starters"][0]["title"] == "Hut" and state["model"] in state["models"]
    doc = client.get("/api/document", params={"source": "Hut.md"}).json()
    assert doc["title"] == "Hut" and [s["name"] for s in doc["sections"]][-2:] == ["Sleeping", "Meals"]
    assert "There are 40 beds in the hut." in doc["sections"][-2]["html"]
    assert client.get("/api/document", params={"source": "../secret.md"}).status_code == 404


def test_a_document_is_added_replaced_and_removed(web, pipeline):
    client = web()
    assert client.put("/api/documents/New%20rules.md", content=b"# Rules\n\nNo dogs.").json() == {"replaced": False}
    assert client.get("/api/state").json()["pending"] == 1
    assert client.post("/api/index", json={}).json()["messages"] == [{"kind": "success", "text": "Added 1 document in 1 second."}]
    assert [d["name"] for d in client.get("/api/state").json()["library"]] == ["Hut", "New rules"]
    assert client.put("/api/documents/New%20rules.md", content=b"# Rules\n\nDogs are fine.").json() == {"replaced": True}
    (pipeline.settings.docs_dir / "Hut.md").unlink()
    assert client.get("/api/state").json()["missing"] == 1
    text = client.post("/api/index", json={}).json()["messages"][0]["text"]
    assert text.startswith("Updated 1 document, removed 1 document")
    assert client.post("/api/index", json={}).json()["messages"][0]["text"] == "Everything is up to date."
    assert client.post("/api/index", json={"full": True}).json()["messages"][0]["text"].startswith("Read 1 document in")


def test_a_file_with_a_dangerous_name_is_not_saved(web, pipeline):
    client, folder = web(), pipeline.settings.docs_dir.parent
    before = sorted(p for p in folder.rglob("*") if "db" not in p.parts)
    for name in ("evil.exe", "notes", ".hidden.md", "~$open.docx", "..%5Coutside.md", "a%3Ab.md", "a%00.md", "..%2Foutside.md", "%2E%2E%2Foutside.md"):
        assert client.put(f"/api/documents/{name}", content=b"x").status_code in (404, 405, 415), name
    assert sorted(p for p in folder.rglob("*") if "db" not in p.parts) == before


def test_a_file_that_is_too_large_is_not_saved(web, pipeline, monkeypatch):
    monkeypatch.setattr("rag.web.server.MAX_UPLOAD", 10)
    assert web().put("/api/documents/big.md", content=b"x" * 11).status_code == 413
    assert not (pipeline.settings.docs_dir / "big.md").exists()


def test_a_scanned_file_is_named_once_and_not_new_every_time(web, pipeline):
    client = web()
    (pipeline.settings.docs_dir / "empty.md").write_text("", encoding="utf-8")
    messages = client.post("/api/index", json={}).json()["messages"]
    assert any("empty.md has no text" in m["text"] for m in messages) and client.get("/api/state").json()["pending"] == 0


# ---------- who may ask, and what may reach the page ----------

def test_only_the_page_on_this_computer_gets_an_answer(web, pipeline):
    client = web()
    assert client.get("/api/state", headers={"host": "evil.example:8500"}).status_code == 403  # DNS rebinding
    assert client.get("/api/state", headers={"host": "localhost.evil.example"}).status_code == 403
    for host in ("localhost:8500", "127.0.0.1:8500", "[::1]:8500", "LOCALHOST"):
        assert client.get("/health", headers={"host": host}).status_code == 200
    stranger = TestClient(create_app(pipeline), base_url="http://localhost:8500")  # another site can't send the page's header
    for method, path in (("POST", "/api/ask"), ("POST", "/api/stop"), ("POST", "/api/index"), ("PUT", "/api/documents/a.md"), ("DELETE", "/api/conversations/a")):
        assert stranger.request(method, path, content=b"{}").status_code == 403
    assert stranger.get("/").status_code == 200
    everyone = TestClient(create_app(pipeline, any_host=True), base_url="http://192.168.1.5:8500")
    assert everyone.get("/health").status_code == 200


def test_the_page_may_load_nothing_from_elsewhere(web):
    client = web()
    for path in ("/", "/c/0123", "/static/app.css", "/api/state"):
        policy = client.get(path).headers["content-security-policy"]
        assert "default-src 'none'" in policy and "unsafe" not in policy and "http" not in policy
    for file in STATIC.rglob("*"):
        if file.suffix in (".html", ".css", ".js"):
            text = file.read_text(encoding="utf-8")
            assert not re.search(r"(?:src|href|url|import|fetch)\W{0,3}(?:https?:)?//", text), file.name
            if file.suffix == ".html":
                assert not re.search(r"\sstyle=|\son\w+=|<script>|<style>", text)  # the policy would block them
    assert client.get("/static/../server.py").status_code == 404 and client.get("/static/%2e%2e/server.py").status_code == 404


@pytest.mark.parametrize("text", [
    "<script>alert(1)</script>", "<img src=x onerror=alert(1)>", "![x](https://evil.example/?q=secret)", "[x](javascript:alert(1))",
    "[x](data:text/html,hi)", "[x](JaVaScRiPt:alert(1))", "![x][1]\n\n[1]: https://evil.example/a.png", "[x](/api/stop)", "`<b>`",
])
def test_text_from_a_model_or_a_document_brings_nothing_onto_the_page(text):
    for page in (answer_html(text, "t0"), document_html(text, markdown=True), document_html(text, markdown=False)):
        assert not re.search(r"<(?:script|img|iframe|b)\b", page)
        assert not re.search(r"<a[^>]*href=\"(?!https?:|mailto:|#t\d)", page)


def test_a_link_opens_elsewhere_and_a_table_stays_one():
    assert 'href="https://example.org/?a=1&amp;b=2" target="_blank" rel="noopener noreferrer"' in answer_html("[x](https://example.org/?a=1&b=2)", "t0")
    assert "<table>" in document_html("| a | b |\n|---|---|\n| 1 | 2 |", markdown=False)
    assert document_html("One\nline\n\nTwo & <3", markdown=False) == '<p class="plain">One\nline</p><p class="plain">Two &amp; &lt;3</p>'


def test_a_citation_number_stays_with_its_sentence():
    assert answer_html("It has 40 beds [1].", "t0") == '<p>It has 40 beds&nbsp;<a class="cite" href="#t0-1">1</a>.</p>\n'


def test_only_the_citation_that_failed_the_check_is_marked():
    passages = ["There are 40 beds in the hut.", "Breakfast is served at seven in the morning."]
    answer = "## Beds\n- There are 40 beds in the hut [1]. Dinner costs 90 dollars per person [1, 2].\n- Breakfast is served at seven [2]."
    page = answer_html(answer, "t0", check_citations(answer, passages))
    assert re.findall(r'class="cite( doubt)?" href="#t0-(\d)"', page) == [("", "1"), (" doubt", "1"), (" doubt", "2"), ("", "2")]
    assert "\ue000" not in page


def test_a_mark_in_the_answer_itself_changes_nothing():
    assert answer_html("One\ue000 two [1].", "t0") == answer_html("One two [1].", "t0")


def test_every_kind_of_document_has_a_name_for_its_binder():
    assert set(_KINDS) == SUPPORTED_SUFFIXES


def test_the_page_has_every_element_its_scripts_look_up():
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    scripts = "".join(f.read_text(encoding="utf-8") for f in (STATIC / "js").glob("*.js"))
    wanted = set(re.findall(r'\$\("([a-z-]+)"\)', scripts)) - {"next-proof"}  # made by the reader itself
    assert len(wanted) > 20 and wanted <= set(re.findall(r'id="([a-z-]+)"', page))


def test_code_keeps_its_brackets():
    assert "argv[1]" in answer_html("Use `argv[1]` [2].", "t3") and 'href="#t3-2"' in answer_html("Use `argv[1]` [2].", "t3")


def test_docker_lets_only_this_computer_in_unless_told_otherwise(pipeline, monkeypatch):
    """In a container the server listens on every address, and DOCCHAT_BIND says where Docker lets requests in."""
    started = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **options: started.update(app=app, **options))
    monkeypatch.setattr("rag.web.server.RAGPipeline", lambda settings: pipeline)
    monkeypatch.setattr(pipeline, "warm_up", lambda: [], raising=False)

    def status(host, bind=None):
        monkeypatch.delenv("DOCCHAT_BIND", raising=False)
        if bind:
            monkeypatch.setenv("DOCCHAT_BIND", bind)
        serve(host, 8501, open_page=False)
        assert started["host"] == host
        return TestClient(started["app"], base_url="http://192.168.1.5:8501").get("/health").status_code
    assert [status("127.0.0.1"), status("0.0.0.0", "127.0.0.1"), status("0.0.0.0", "0.0.0.0"), status("0.0.0.0")] == [403, 403, 200, 200]
    compose = (Path(__file__).parent.parent / "docker-compose.yml").read_text(encoding="utf-8")
    assert "DOCCHAT_BIND: ${DOCCHAT_BIND:-127.0.0.1}" in compose


@pytest.mark.parametrize("source, name", [
    ("sample/student-handbook.md", "Student handbook"), ("price_list.txt", "Price list"), ("report-2024-05.pdf", "Report 2024-05"),
    ("2024-05.md", "2024-05"), ("BR-05.md", "BR-05"), ("KX-102.pdf", "KX-102"), ("Tern-City guide.md", "Tern-City guide"), ("hut.md", "hut"), ("_.md", "_")])
def test_file_names_become_titles_but_codes_and_dates_stay(source, name):
    assert book_name(source) == name
