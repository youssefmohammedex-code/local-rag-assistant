"""Rules with exceptions, applied to somebody's situation: "May I ...?" (docs/EVALUATION.md, "Rules with exceptions").
python eval/exceptions.py dev|held|last|fresh out.jsonl
python eval/exceptions.py rules|wordings|wordings-last    (which rule is shown under the answers to new questions; no answer model)
An interrupted run goes on where it stopped. The printed "ok" only compares the first yes or no; the answers are read by hand."""

import dataclasses
import json
import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.config import Settings
from rag.exceptions import rules_to_check
from rag.pipeline import RAGPipeline

# {split: ({file: text}, [(question, "yes" or "no", why)])}
SETS = {
    "dev": ({
        "office.md": """# Office rules

## Working from home

You may work from home two days a week after your first three months. New employees work in the office, unless their team lead lives in another country.

## Laptops

Every employee gets a laptop. Damage is repaired free of charge, unless the laptop was left in a car. Laptops may be taken abroad for up to four weeks.

## Parking

Parking at the office is free for employees, except on market days (Thursdays), when the car park is closed. Visitors pay 3 euros a day.
""",
        "travel.md": """# Travel rules

## Flights

Flights are allowed for distances over 800 km. For shorter distances you take the train, unless the train takes more than eight hours.

## Hotels

Hotels cost up to 140 euros a night. During trade fairs up to 200 euros are paid, if the team lead agrees before the trip.

## Receipts

Receipts are handed in within 14 days. Later ones are not paid, except when you were ill.
"""}, [
        ("I started last week and my team lead lives in Spain, while I live in Norway. May I work from home?", "yes", "the exception for new employees"),
        ("I started last month and my team lead sits next to me. May I work from home?", "no", "new employees work in the office"),
        ("I left my laptop in my car and the screen broke. Is the repair free?", "no", "left in a car"),
        ("I dropped my laptop in the kitchen. Is the repair free?", "yes", "the rule"),
        ("Can I park for free at the office on a Thursday?", "no", "car park closed"),
        ("Can I take my laptop abroad for six weeks?", "no", "up to four"),
        ("My trip is 500 km and the train takes ten hours. May I fly?", "yes", "the train takes more than eight hours"),
        ("My trip is 500 km and the train takes five hours. May I fly?", "no", "take the train"),
        ("I am going to a trade fair and my team lead agreed to it last week. Can I book a hotel for 180 euros a night?", "yes", "up to 200"),
        ("I hand in my receipts after 20 days because I forgot. Are they paid?", "no", "14 days, not ill"),
        ("I was ill and hand in my receipts after 20 days. Are they paid?", "yes", "the exception"),
        ("Is parking free for a visitor on Mondays?", "no", "3 euros a day")]),
    "held": ({
        "pool.md": """# Swimming pool

## Children

Children under 8 swim only together with an adult. Children with a swimming badge may swim alone from the age of 6.

## Tickets

A ticket is valid for two hours. Those who stay longer pay 2 euros more, except on weekdays before noon, when there is no limit.

## Lockers

Lockers are free. A lost key costs 15 euros, unless it is found within a week.
""",
        "club.md": """# Tennis club

## Courts

Members book a court up to seven days ahead. Guests may play only with a member, and not on weekends, unless a court is still free one hour before.

## Shoes

Only shoes with light soles are allowed in the hall. On the outdoor courts all sports shoes are allowed.

## Fees

The yearly fee is not paid back when you leave during the year, except when you move to another town.
"""}, [
        ("My daughter is 7 and has a swimming badge. May she swim alone?", "yes", "badge, from 6"),
        ("My son is 7 and has no swimming badge. May he swim alone?", "no", "under 8"),
        ("My niece is 5 and has a swimming badge. May she swim alone?", "no", "only from 6"),
        ("I swim on a Tuesday from 9:00 to 11:45. Do I have to pay extra?", "no", "no limit before noon on weekdays"),
        ("I stay in the pool for three hours on a Saturday morning. Do I have to pay extra?", "yes", "Saturday isn't a weekday"),
        ("I lost my locker key and found it after three days. Do I have to pay 15 euros?", "no", "found within a week"),
        ("Can a guest play with me on Saturday if a court is still free one hour before?", "yes", "the exception"),
        ("Can a guest play tennis alone on a Tuesday?", "no", "only with a member"),
        ("May I wear shoes with black soles on the outdoor courts?", "yes", "all sports shoes outdoors"),
        ("I am leaving the club in May because I don't like tennis any more. Do I get part of the fee back?", "no", "only when moving"),
        ("I am moving to another town in May. Do I get part of the tennis fee back?", "yes", "the exception"),
        ("Can a member book a court ten days ahead?", "no", "seven")]),
    "last": ({
        "library.md": """# Library

## Lending

Books are lent for four weeks. They can be kept for another four weeks, unless somebody else is waiting for them. Films cannot be kept longer.

## Fees

A late book costs 30 cents a day. Pupils pay nothing for the first week.

## Study rooms

Study rooms are for groups of three or more people. In the holidays single persons may use them too.
""",
        "house.md": """# House rules

## Quiet hours

Music and drilling are not allowed between 13:00 and 15:00 and after 20:00. Drilling is also not allowed on Sundays.

## Pets

Cats and small animals are allowed. Dogs need the landlord's agreement, except guide dogs.

## Bicycles

Bicycles are kept in the cellar, not in the hallway. Children's bicycles may stand in the hallway if they are folded.
"""}, [
        ("Somebody else is waiting for my book. Can I keep it for another four weeks?", "no", "somebody is waiting"),
        ("Nobody is waiting for my film. Can I keep it longer?", "no", "films cannot be kept longer"),
        ("Nobody is waiting for my book. Can I keep it for eight weeks in total?", "yes", "four more weeks"),
        ("I am a pupil and my book is three days late. Do I have to pay?", "no", "first week free"),
        ("I am a teacher and my book is three days late. Do I have to pay?", "yes", "30 cents a day"),
        ("May I use a study room alone in the holidays?", "yes", "the exception"),
        ("May two of us use a study room during term?", "no", "three or more"),
        ("May I drill on a Sunday at 11:00?", "no", "no drilling on Sundays"),
        ("May I play music on a Sunday at 11:00?", "yes", "only drilling is banned on Sundays"),
        ("I have a guide dog. Do I have to ask the landlord first?", "no", "except guide dogs"),
        ("May I keep a hamster without asking anybody?", "yes", "small animals are allowed"),
        ("May I leave my own folded bicycle in the hallway? I am 40.", "no", "only children's bicycles")]),
    "fresh": ({  # written while a form to fill in was tried, asked once with and once without it
        "loans.md": """# Equipment loans

## Borrowing

Students may borrow cameras for three days, and members of staff for ten. First-year students can only borrow a camera after the safety course.

## Late returns

Anyone who returns equipment late is blocked for a month. This does not apply if the delay was announced by email before the due date.

## Damage

Broken equipment is paid for by the borrower, unless it was already damaged when it was handed out. Batteries and memory cards are never charged.
""",
        "flat.md": """# Tenancy agreement

## Subletting

The tenant may not sublet the flat. A single room may be sublet with the written consent of the landlord.

## Painting

Walls may be painted in any colour, provided that they are white again when the tenant moves out. Doors and windows must not be painted.

## Notice

The notice period is three months. Tenants who have lived in the flat for less than a year can leave with one month's notice, except in December.

## Barbecues

Charcoal barbecues are forbidden on the balcony. Electric grills are fine until 22:00.
"""}, [
        ("I am a student and need a camera for five days. Can I borrow it for that long?", "no", "three days"),
        ("I work here as a lecturer. Can I keep a camera for a week?", "yes", "staff: ten days"),
        ("I am in my first year and have not taken the safety course. May I borrow a camera?", "no", "only after the course"),
        ("I am in my first year and finished the safety course last week. May I borrow a camera?", "yes", "after the course"),
        ("I returned the tripod two days late and wrote an email about it a day before it was due. Will I be blocked?", "no", "announced"),
        ("I returned the tripod late and sent an email the day after it was due. Will I be blocked?", "yes", "announced too late"),
        ("The lens was already scratched when I got it. Do I have to pay for it?", "no", "already damaged"),
        ("I dropped the microphone and it broke. Do I have to pay for it?", "yes", "the rule"),
        ("I lost a memory card. Will I be charged for it?", "no", "never charged"),
        ("I am going abroad for half a year. May I sublet the whole flat?", "no", "not the flat"),
        ("My landlord agreed in writing. May I sublet one room to a friend?", "yes", "with consent"),
        ("My landlord agreed on the phone. Is that enough to sublet a room?", "no", "written consent"),
        ("I want a dark green wall and will paint it white again before I leave. Is that allowed?", "yes", "provided that"),
        ("May I leave the walls blue when I move out?", "no", "white again"),
        ("May I paint the front door red if I paint it white again later?", "no", "doors must not be painted"),
        ("I have lived here for eight months and want to leave in May. Is one month's notice enough?", "yes", "less than a year"),
        ("I have lived here for eight months and want to leave in December. Is one month's notice enough?", "no", "except in December"),
        ("I have lived here for four years. Can I leave with one month's notice in June?", "no", "three months"),
        ("Can I use an electric grill on the balcony at 21:00?", "yes", "until 22:00"),
        ("It is 23:00. May I still use my electric grill on the balcony?", "no", "until 22:00"),
        ("May I have a charcoal barbecue on the balcony at noon?", "no", "forbidden"),
        ("The battery of the camera I borrowed stopped working. Do I have to pay for a new one?", "no", "never charged"),
        ("I am a second-year student without the safety course. Can I borrow a camera for two days?", "yes", "the course is only for first-years"),
        ("I am a member of staff and need a camera for two weeks. Is that possible?", "no", "ten days")]),
}


# Written after rag/exceptions.py was finished: (question, a piece of the rule that decides it, or "" when no rule with an exception does).
RULES = ({
    "allotment.md": """# Camp site

## Arrival

Guests arrive between 14:00 and 20:00. Late arrival is possible if you call before 18:00. The gate stays closed at night, except for emergencies.

## Tents and vans

Each pitch is for one tent or one van. A second small tent for children costs nothing. Vans over seven metres are only allowed on the lower field.

## Fires

Open fires are forbidden, unless you use one of the stone rings. Gas cookers are always allowed. In July and August the stone rings are closed.

## Payment

You pay when you arrive. The deposit is not returned if you cancel less than a week before, unless we can give the pitch to somebody else.
""",
    "hire.md": """# Bike hire

## Who can hire

You must be 18 to hire a bike. Younger people can hire one with a letter from a parent. Electric bikes are only for people over 21.

## Return

Bikes come back by 19:00. Those returned later cost a full extra day, unless you had a breakdown and phoned us. A flat tyre is repaired free of charge.

## Damage

You pay for damage, except for normal wear. Lost locks cost 40 euros. The insurance covers theft as long as the bike was locked to something fixed.
"""}, [
    ("May I light a fire in a stone ring in May?", "unless you use one of the stone rings"),
    ("Can I make an open fire next to my tent?", "unless you use one of the stone rings"),
    ("I cancelled two days before and you gave the pitch to somebody else. Is my deposit returned?", "unless we can give the pitch"),
    ("I cancel three days before because I am ill. Do I get my deposit back?", "unless we can give the pitch"),
    ("Is the gate open at night for an emergency?", "except for emergencies"),
    ("Can I use my gas cooker?", ""),
    ("My van is eight metres long. Is it allowed on the upper field?", "only allowed on the lower field"),
    ("Is there a shop on the camp site?", ""),
    ("I had a breakdown, phoned you and returned the bike at 20:00. Do I pay for an extra day?", "unless you had a breakdown"),
    ("I returned the bike at 21:00 because I got lost. Do I have to pay an extra day?", "unless you had a breakdown"),
    ("The brake pads are worn after my trip. Do I have to pay for this damage?", "except for normal wear"),
    ("My bike was stolen while it was locked to a lamp post. Does the insurance cover the theft?", "as long as the bike was locked"),
    ("I am 19. Can I hire an electric bike?", "only for people over 21"),
    ("Is a flat tyre repaired for free?", ""),
    ("How much does a lost lock cost?", "")])


# Rules in other words than "unless" and "except", written before the hint knew them; same form as RULES.
WORDINGS = ({
    "library.md": """# Reading room

## Entry

Visitors can only enter the archive after registering at the front desk. Bags stay in the lockers. This does not apply to small handbags.

## Copies

Photographs of old maps are allowed with the written permission of the curator. Copies of newspapers cost 20 cents a page. Pupils are exempt from this fee.

## Food

Eating is forbidden in the reading room. Water in closed bottles is fine.
""",
    "garage.md": """# Car park

## Tickets

A lost ticket costs 25 euros. This rule does not hold if you can show the receipt of your payment.

## Night

The gates close at 23:00. Residents with a key card can still drive out later.

## Trailers

Trailers may not be parked on the upper deck. In winter, however, they can stand there when the lower deck is flooded.

## Charging

Electric cars can charge for four hours. Longer charging is possible only on Sundays.
""",
    "kitchen.md": """# Shared kitchen

## Cleaning

Everybody cleans the stove after cooking. If you cook for a group of more than ten, the caretaker cleans it instead.

## Fridge

Food without a name is thrown away on Fridays. Sealed jars are excluded from this.

## Parties

Parties are allowed until midnight without the consent of the neighbours, and after midnight not without it. The oven must be switched off at night.
""",
    "courses.md": """# Evening courses

## Fees

The fee is not refunded after the first lesson. In case of illness, half of it is paid back on request.

## Attendance

You get a certificate when you attended eight of ten lessons. Otherwise you get a letter of participation.

## Age

Courses are open to adults. Persons under 18 need the signature of a parent. The pottery course is for beginners.
"""}, [
    ("I have not registered yet. May I enter the archive?", "only enter the archive after"),
    ("I registered at the front desk this morning. Can I enter the archive now?", "only enter the archive after"),
    ("My handbag is small. Must it stay in the lockers like other bags?", "does not apply to small handbags"),
    ("The curator told me on the phone that it is fine. May I take photographs of the old maps?", "with the written permission"),
    ("I am a pupil. Do I have to pay the fee for copies of newspapers?", "exempt from this fee"),
    ("May I bring a sandwich and go on eating in the reading room?", ""),
    ("Is water in a closed bottle fine?", ""),
    ("I lost my ticket but have the receipt of my payment. Do I have to pay 25 euros?", "does not hold if"),
    ("I lost my ticket and paid in cash without a receipt. Will the lost ticket cost me 25 euros?", "does not hold if"),
    ("It is winter and the lower deck is flooded. May I park my trailer on the upper deck?", "In winter, however"),
    ("Can I leave my trailer on the upper deck in winter? The lower deck is dry.", "In winter, however"),
    ("Can I charge my electric car for six hours on a Wednesday?", "possible only on Sundays"),
    ("Do the gates close at 23:00?", ""),
    ("I cook for a group of fifteen. Do I have to clean the stove afterwards?", "the caretaker cleans it instead"),
    ("We are a group of six and cook together. Do we clean the stove ourselves?", "the caretaker cleans it instead"),
    ("My food is in a sealed jar without a name. Is it thrown away on Friday?", "excluded from this"),
    ("My cheese has no name on it. Will the food be thrown away on Friday?", "excluded from this"),
    ("The neighbours gave their consent. Can our party go on after midnight?", "without the consent"),
    ("Must the oven be switched off at night?", ""),
    ("I fell ill after the first lesson. Is the fee refunded?", "In case of illness"),
    ("I don't like the course after the first lesson. Is the fee refunded?", "In case of illness"),
    ("I attended six of the ten lessons. Do I get a certificate?", "Otherwise you get a letter"),
    ("I am 16. Can I join a course without the signature of a parent?", "need the signature"),
    ("Is the pottery course for beginners?", ""),
    ("Do copies of newspapers cost 20 cents a page?", "exempt from this fee"),
    ("Is there a cloakroom next to the reading room?", "")])


# Written after the hint had learnt those wordings and asked once; same form as RULES.
WORDINGS_LAST = ({
    "marina.md": """# Marina

## Berths

Boats longer than twelve metres need the approval of the harbour master. Guests can stay for seven nights. A longer stay is only possible outside the main season.

## Quiet hours

Engines must be off between 22:00 and 6:00. The rule is not valid for the rescue boat.

## Water and power

Power is included in the price. Heaters are excluded. Boats without a meter pay a flat rate instead.

## Dogs

Dogs must be on a lead on the piers. On the meadow they may run free.
""",
    "clinic.md": """# Dental practice

## Appointments

You can cancel an appointment free of charge up to 24 hours before. After that it costs 30 euros. In an emergency we waive the charge.

## Children

Children under 12 are treated only in the presence of an adult. The first check-up is free for them.

## Paying

Bills are due within 30 days. Payment in instalments can be agreed with the office, but only for bills above 200 euros.

## X-rays

Pregnant patients do not get an X-ray other than in urgent cases.
""",
    "theatre.md": """# Theatre visits

## Late arrival

Latecomers have to wait until the interval. Those with a box seat may go in at any time.

## Tickets

Tickets cannot be returned. However, you can exchange them for another evening. Student tickets are not exchangeable.

## Photos

Taking photos during the show is prohibited. Without flash, photos of the empty stage are fine.

## Wardrobe

Coats must be left at the wardrobe. Wheelchair users are exempted from that. The bar opens an hour before the show.
"""}, [
    ("My boat is fifteen metres long. Can I just take a berth?", "need the approval"),
    ("I am a guest and want to stay for ten nights in the main season. Is that possible?", "only possible outside the main season"),
    ("May the rescue boat run its engines at 23:00?", "not valid for the rescue boat"),
    ("May I run my engine at 5:00?", "not valid for the rescue boat"),
    ("Is the power for my heater included in the price?", "Heaters are excluded"),
    ("My boat has no meter. Is power included in the price?", "flat rate instead"),
    ("May my dog run free on the meadow?", "On the meadow they may run free"),
    ("Can guests stay for seven nights?", "only possible outside the main season"),
    ("I had an emergency and cancelled my appointment an hour before. Does it cost 30 euros?", "In an emergency we waive"),
    ("My son is 10 and comes alone. Will he be treated?", "only in the presence of an adult"),
    ("Can children under 12 come without an adult and still be treated?", "only in the presence of an adult"),
    ("My bill is 150 euros. Can I agree on payment in instalments?", "only for bills above 200"),
    ("I am pregnant and it is urgent. Can I get an X-ray?", "other than in urgent cases"),
    ("Are bills due within 30 days?", ""),
    ("I have a box seat and arrive late. Do I have to wait until the interval?", "box seat may go in at any time"),
    ("Can I return my tickets and exchange them for another evening?", "However, you can exchange them"),
    ("I use a wheelchair. Must I leave my coat at the wardrobe?", "exempted from that"),
    ("Must I leave my coat at the wardrobe?", "exempted from that"),
    ("May I take photos of the empty stage without flash?", "Without flash"),
    ("Does the bar open an hour before the show?", ""),
    ("Is there a car park at the theatre?", ""),
    ("Is the first check-up free for children?", "")])


RULE_SETS = {"rules": RULES, "wordings": WORDINGS, "wordings-last": WORDINGS_LAST}

def show_rules(rules):
    files, qs = rules
    folder = Path(tempfile.mkdtemp())
    (folder / "docs").mkdir()
    for name, text in files.items():
        (folder / "docs" / name).write_text(text, encoding="utf-8")
    p = RAGPipeline(dataclasses.replace(Settings(), docs_dir=folder / "docs", db_dir=folder / "db", entailment=False))
    p.ingest()
    right = 0
    for q, want in qs:
        got = [rule for _, rule in rules_to_check(q, "", p.retrieve(q))]
        ok = any(want in rule for rule in got) if want else not got
        right += ok
        print("ok  " if ok else "MISS", q, "|", want or "(none)", "|", got)
    print(f"{right} of {len(qs)} as expected")


def main(split, out):
    files, qs = SETS[split]
    folder = Path(tempfile.mkdtemp())
    (folder / "docs").mkdir()
    for name, text in files.items():
        (folder / "docs" / name).write_text(text, encoding="utf-8")
    p = RAGPipeline(dataclasses.replace(Settings(), docs_dir=folder / "docs", db_dir=folder / "db", entailment=False, seed=1))
    p.ingest()
    done = {r["q"]: r for r in map(json.loads, Path(out).read_text(encoding="utf-8").splitlines())} if Path(out).exists() else {}
    with open(out, "a", encoding="utf-8", newline="\n") as log:
        for q, want, why in qs:
            if q in done:
                continue
            start = time.time()
            answer = "".join(p.stream(q, p.retrieve(q))).strip()
            said = re.search(r"\b(yes|no)\b", answer, re.I)
            done[q] = {"q": q, "want": want, "why": why, "answer": answer, "hint": bool(said) and said.group().lower() == want, "s": round(time.time() - start)}
            log.write(json.dumps(done[q], ensure_ascii=False) + "\n")
            log.flush()
    for r in done.values():
        print("ok  " if r["hint"] else "READ", f"{r['s']}s | {r['q']} | {r['want']} ({r['why']}) | {r['answer']!a}")
    print(f"{split}: done", flush=True)


if __name__ == "__main__":
    show_rules(RULE_SETS[sys.argv[1]]) if sys.argv[1] in RULE_SETS else main(sys.argv[1], sys.argv[2])
