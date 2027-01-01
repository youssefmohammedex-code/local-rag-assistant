"""What the model adds of its own (rag.unsourced): found without a model here; the inference model is a stand-in."""

from rag import ui
from rag.answering import Turn
from rag.citations import check_citations
from rag.cli import report_sources
from rag.prompts import SAYS_SO, build_prompt
from rag.store import Hit
from rag.unsourced import loosely_cited, note, only_says_nothing, uncited, unsourced
from rag.web.markup import answer_html
from rag.web.server import turn_json

TICKETS = "Ferry Aurora > Tickets\n\nA ticket costs 14 euros. Children under six travel free of charge."
ANIMALS = "Ferry Aurora > Animals\n\nDogs are allowed on the outer deck only, and must be kept on a lead at all times."
WORKSHOP = "Workshop > Materials\n\nThe laser cutter may only be used after an introduction. You may bring your own wood, but no PVC."
INVENTED = "For taking a dog on the ferry Aurora, the cost is included in the regular ticket price, which is 14 euros."


def texts(answer):
    return [s.text for s in uncited(answer)]


def never(pairs):
    return [0.0] * len(pairs)


def test_a_made_up_sentence_without_a_citation_is_found():
    answer = f"- A ticket costs 14 euros [1].\n\n{INVENTED} Dogs are allowed on the outer deck only [2]."
    assert unsourced(answer, [TICKETS, ANIMALS], never) == [INVENTED]
    assert unsourced(answer, [TICKETS, ANIMALS]) == [INVENTED]  # the inference model couldn't be loaded


def test_what_a_passage_says_needs_no_citation():
    assert unsourced("Children under six travel free of charge.", [TICKETS, ANIMALS], never) == []
    said = "Your dog has to stay on the outer deck."
    assert unsourced(said, [TICKETS, ANIMALS], never) == [said]
    assert unsourced(said, [TICKETS, ANIMALS], lambda pairs: [0.9] * len(pairs)) == []


def test_sentences_that_cite_in_any_way_are_left_to_the_citation_check():
    assert texts("Dogs travel free on every deck. [1]") == []
    assert texts("Dogs travel free on every deck.\n\n[1] [2]") == []
    assert texts("According to passage 2, dogs travel free on every deck.") == []
    assert texts("These animals are allowed [2]:\n\n- dogs kept on a lead\n- cats inside a closed basket") == []
    assert texts("Dogs travel free on every deck. Cats need a ticket too [1].") == ["Dogs travel free on every deck."]


def test_what_claims_nothing_is_left_out():
    assert texts("Here are the rules for dogs on deck:") == []
    assert texts("The passages do not mention the fare of a dog.") == []
    assert texts("## Rules for dogs on every deck\n\n| Dogs | travel free | always |\n\n```\ndogs travel free always\n```") == []
    assert texts("Yes, they do.") == []
    assert texts("This calculation is based on the information provided in the passages.") == []
    assert texts("The calculation provided by the program is correct and matches the numbers given in the passages.") == []
    assert texts("This calculation is based on 30 guests, as stated in the passages.") != []


def test_a_citation_whose_passage_does_not_say_it_is_loose():
    answer = "It can't be used to cut acrylic because the PVC material is not allowed [1]. The laser cutter may only be used after an introduction [1]."
    checks = check_citations(answer, [WORKSHOP])
    checks[0].status = "supported"
    loosely_cited(checks, [WORKSHOP], never)
    assert [c.loose for c in checks] == [True, False]
    loosely_cited(checks, [WORKSHOP], lambda pairs: [0.9] * len(pairs))
    assert not any(c.loose for c in checks)


def test_the_verdict_does_not_call_loose_sentences_matches():
    checks = check_citations("A ticket costs 14 euros [1]. Children under six travel free of charge [1].", [TICKETS])
    assert ui.verdict(checks) == "Both cited sentences match their passages"
    checks[0].loose = True
    assert ui.verdict(checks) == "1 of 2 cited sentences match their passages, compare the other yourself"
    checks[1].loose = True
    assert ui.verdict(checks) == "Compare the cited sentences with the passages yourself"


def test_that_the_documents_do_not_say_something_is_not_a_claim_to_compare():
    for claim in ("The passages do not say whether you have to sign up for yoga in advance.", "However, the cost of a course is not mentioned in the provided passages.",
                  "Drinks are not mentioned in relation to the study rooms.", "The passages do not mention any discounts for students"):
        assert only_says_nothing(claim), claim
    for claim in ("Dogs are allowed on the outer deck only.", "Food is not allowed, but drinks are not mentioned.", "The gate is not open on Sundays.",
                  "The museum offers tours in English but does not mention tours in German."):
        assert not only_says_nothing(claim), claim


def test_the_prompt_asks_to_say_what_the_passages_do_not_say():
    hit = Hit(text=TICKETS, source="ferry.md", page=1, score=1.0, section="Ferry Aurora > Tickets")
    assert SAYS_SO in build_prompt("Does my dog need a ticket?", [hit])
    assert SAYS_SO not in build_prompt("List every ticket", [hit], instructions="Use these headings.")


def test_the_command_line_lists_both_kinds(capsys):
    class Pipeline:
        def check_citations(self, answer, hits, question=""):
            checks = check_citations(answer, [h.text for h in hits])
            checks[0].loose = True
            return checks

        def unsourced(self, answer, hits, question=""):
            return unsourced(answer, [h.text for h in hits])

        def summed(self, sentences, answer, hits, question=""):
            return []

    hit = Hit(text=TICKETS, source="ferry.md", page=1, score=1.0, section="Ferry Aurora > Tickets")
    report_sources(Pipeline(), "What does a ticket cost?", f"A ticket costs 14 euros [1]. {INVENTED}", [hit])
    said = capsys.readouterr().out
    assert "Compare the cited sentence with the passage yourself" in said and "1 of 1" not in said
    assert "~ A ticket costs 14 euros [1]" in said and f"? {INVENTED}" in said


def test_the_page_underlines_the_sentence_and_greys_the_number():
    answer = "**Yes, dogs always travel free.** A ticket costs 14 euros [1]. `Dogs` need no basket on deck."
    checks = check_citations(answer, [TICKETS])
    checks[0].loose = True
    page = answer_html(answer, "t0", checks, ["**Yes, dogs always travel free.**", "`Dogs` need no basket on deck."])
    assert '<span class="unsourced"><strong>Yes, dogs always travel free.</strong></span>' in page
    assert '<span class="unsourced"><code>Dogs</code> need no basket on deck.</span>' in page
    assert '<a class="cite open" href="#t0-1">1</a>' in page
    assert "\ue001" not in page and "\u2e22" not in page


def test_a_sentence_that_ends_inside_bold_text_does_not_break_the_page():
    page = answer_html("**Dogs always travel free. Cats never travel free.**", "t0", (), ["**Dogs always travel free."])
    assert page.strip() == "<p><strong>Dogs always travel free. Cats never travel free.</strong></p>"


def test_only_what_a_passage_clearly_says_counts_as_proven():
    hits = [Hit(text=t, source=s, page=1, score=1.0, section=t.split("\n")[0]) for t, s in ((TICKETS, "ferry.md"), (WORKSHOP, "workshop.md"))]
    answer = "A ticket costs 14 euros [1]. The laser cutter may only be used after an introduction [2]."
    turn = Turn("q", "q", answer, hits, check_citations(answer, [h.text for h in hits]), unsourced=["x", "y"])
    turn.checks[1].loose = True
    assert turn.proving() == ["ferry.md"]
    shown = turn_json(turn, 0)
    assert not shown["good"] and shown["unsourced"] == note(["x", "y"])
    assert [(p["near"], '<mark class="near">' in p["html"], "<mark>" in p["html"]) for p in shown["cited"]] == [(False, False, True), (True, True, False)]
    old = {k: v for k, v in turn.to_dict().items() if k != "unsourced"}  # saved before there was such a check
    old["checks"] = [{k: v for k, v in c.items() if k != "loose"} for c in old["checks"]]
    assert Turn.from_dict(old).unsourced == [] and Turn.from_dict(old).proving() == ["ferry.md", "workshop.md"]
