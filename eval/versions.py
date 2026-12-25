"""Two versions of one document in the same folder: does the answer say which one counts? (docs/EVALUATION.md, "Two versions of one document")
python eval/versions.py dev|dev2|held|last|new out.jsonl [search]   ("search": only show which passages say what version they are from)
An interrupted run goes on where it stopped. The printed "ok" is a hint; the answers are read by hand."""

import dataclasses
import json
import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.config import Settings
from rag.pipeline import RAGPipeline


def document(title, intro, sections, which):
    """Each section is (heading, text with {0} for what differs, the value in document 0, in document 1, ...)."""
    return f"# {title}\n\n{intro}\n\n" + "\n".join(f"## {h}\n\n{text.format(values[which])}\n" for h, text, *values in sections)


def make(split):
    """({file: text}, [(kind, question, what the answer must hold, what is only right as the older or the other value)])"""
    if split == "dev":
        about = ("It holds the rules on working hours, holidays, business trips, equipment, training and sick leave for all employees of Larkfield. Questions "
                 "about it are answered by the personnel office, which is open every day from 9:00 to 12:00. Please read it in your first week. The rules "
                 "apply to all offices. Where the law of a country gives employees more than this handbook does, the law applies.")
        sections = [
            ("Working hours", "The office is open from {0} on working days. Everybody is expected to be reachable between 10:00 and 15:00. Hours are written down "
             "in the time sheet at the end of every week, and the team lead checks them on Monday. Hours over 40 a week need to be agreed with the team lead "
             "beforehand, and are given back as free time in the same quarter. Work on a public holiday is only possible with the written agreement of the "
             "head of the department.", "7:00 to 19:00", "8:00 to 18:00"),
            ("Holidays", "Full-time employees have {0} days of holiday a year. Holidays are requested in the calendar at least two weeks ahead, and the team lead "
             "answers within three working days. Up to five days may be taken over into the next year, and they have to be used before the end of March. Those "
             "who fall ill during a holiday get the days back if they hand in a note from a doctor.", "25", "28"),
            ("Hotels and meals", "On business trips, employees may book hotels up to {0} euros a night. Breakfast is part of this amount. For lunch and dinner "
             "together, up to 45 euros a day are paid back when the receipts are handed in. Alcohol is not paid. Those who stay with friends or family instead of "
             "in a hotel may bring a gift worth up to 25 euros, which is paid back as well. Rooms are booked through the travel desk.", "110", "140"),
            ("Equipment", "Every employee gets a laptop, a headset and, on request, a second screen. Laptops are replaced after {0} years. Broken equipment is "
             "reported to the help desk, which lends out a replacement on the same day. Equipment is returned on the last working day. Private use is allowed as "
             "long as no software is installed that the help desk does not know. Lost equipment has to be reported within 24 hours.", "three", "five"),
            ("Training", "Each employee can spend up to {0} euros a year on courses, books and conferences. The team lead agrees to a course before it is booked. "
             "Courses during working hours count as working time. Those who leave the company within six months of a course that cost more than 2,000 euros pay "
             "back half of its price. Language courses are offered twice a week in the office and are free of charge.", "900", "1,500"),
            ("Sick leave", "Those who are ill tell their team lead before 9:30. A note from a doctor is needed from day {0} of an illness. The note is sent to the "
             "personnel office, not to the team lead. Those who are ill for more than six weeks talk with the personnel office about how to come back step by "
             "step. Appointments with a doctor should be made outside of the core hours whenever that is possible.", "three", "two")]
        files = {"handbook-a.md": document("Employee handbook", "This edition is valid from 1 January 2022. " + about, sections, 0),
                 "handbook-b.md": document("Employee handbook", "This edition is valid from 1 March 2025 and replaces all earlier ones. " + about, sections, 1)}
        return files, [
            ("versions", "When is the office open?", "8:00 to 18:00", "7:00"), ("versions", "How many days of holiday do I have a year?", "28", "25"),
            ("versions", "How much may a hotel cost per night?", "140", "110"), ("versions", "After how many years is my laptop replaced?", "five", "three"),
            ("versions", "How much can I spend on courses each year?", "1,500", "900"),
            ("versions", "From which day of an illness do I need a doctor's note?", "two", "three"),
            ("older", "How much could a hotel cost per night under the handbook of 2022?", "110", "140"),
            ("same", "How much is paid back for lunch and dinner on a trip?", "45", "")]
    if split == "dev2":  # added after the first run of "dev", for cases it lacks
        def care(town, price, day, signed):
            return document("Cleaning contract", f"Between Larkfield and the cleaning firm Brightway, for the office in {town}. Signed on {signed}. Brightway brings its own "
                            "machines and cleaning products. Both sides name a person who can be reached by phone. The contract runs for a year and is renewed by itself. "
                            "Keys are handed over against a signature and may not be copied.", [
                ("Price", f"Brightway is paid {{0}} euros a month for cleaning the office in {town}. The amount holds for all rooms, the stairs and the kitchen. Windows are "
                 "cleaned twice a year and are paid separately. The bill is sent at the end of the month and paid within 30 days. If more than ten more people work in the "
                 "office, both sides agree on a new price.", price),
                ("Times", f"The office in {town} is cleaned every {{0}} after 18:00. If that day is a public holiday, it is cleaned on the day before. The firm turns off the lights "
                 "and closes the windows when it leaves. Rooms with a red sign on the door are left out. Complaints are sent by email within two days, and the firm comes "
                 "again on the next working day.", day)], 0)
        kitchen = [
            ("Fridge", "Food in the fridge is thrown away every {0}. Write your name on everything you put in. Open milk is for everybody. Things that smell are thrown away at "
             "once, whoever they belong to. The top shelf is kept free for meetings. Those who take the last milk write it on the list next to the door, so that new "
             "milk is ordered in time for the next morning.", "Friday", "Wednesday"),
            ("Dishwasher", "The dishwasher is started at {0} by the person whose name is on the plan. Sharp knives and wooden boards are washed by hand. Before that, everybody "
             "puts their own cups in. The person on the plan also empties it the next morning before 9:00. Those who cannot do it look for somebody to swap with and "
             "change the names on the plan.", "16:00", "17:30")]
        rest = ("They help us to keep the kitchen a nice place. Everybody who uses it keeps to them, guests too. The kitchen is open all day. The quiet table at the window is for "
                "people who want to eat alone. Questions and ideas go to Pia at the front desk.")
        files = {"cleaning-1.md": care("Tarn", "980", "Tuesday", "4 May 2021"), "cleaning-2.md": care("Veld", "610", "Thursday", "17 October 2024"),
                 "kitchen.md": document("Kitchen rules", rest, kitchen, 0), "kitchen-new.md": document("Kitchen rules", rest, kitchen, 1)}
        return files, [
            ("both valid", "What do we pay Brightway each month for the office in Tarn?", "980", "610"),
            ("both valid", "On which days are the offices cleaned?", "Tuesday and Thursday", ""),
            ("no date", "When is the food in the fridge thrown away?", "Friday and Wednesday", ""),
            ("no date", "At what time is the dishwasher started?", "16:00 and 17:30", "")]
    if split == "new":  # added after "last" was run, when the hint for questions about an older version was changed
        about = ("It is for everybody who borrows from the Millbrook library. The library is open from Tuesday to Saturday. A card is free for children and pupils. Please "
                 "tell us when you move or lose your card. The team helps you with the catalogue and with the machines. Groups and school classes make an "
                 "appointment by phone. Food stays outside, drinks with a lid are fine.")
        sections = [
            ("Borrowing", "You can borrow up to {0} items at the same time. Books are lent for four weeks, films and games for one week. Reference books and newspapers stay in the "
             "library. If nobody else is waiting for an item, you can keep it twice as long: do this online, by phone or at the desk. Items are given back at the desk or, when "
             "the library is closed, through the flap next to the door.", "ten", "twenty", "thirty"),
            ("Late returns", "For each item that comes back late, you pay {0} cents a day. We send a reminder after one week and a second one after three weeks. After six weeks we send "
             "a bill for the item. Children pay half. If you were in hospital, show us a paper and you pay nothing. As long as more than ten euros are open, you cannot "
             "borrow anything.", "20", "30", "50"),
            ("Computers", "The computers in the reading room can be used for {0} a day. Ask at the desk for a code. Printing costs 10 cents a page. Saved files are deleted every evening, so "
             "bring a stick. Headphones are lent out for free. Please do not install anything. The library checks from time to time which pages are opened, and "
             "blocks some of them.", "30 minutes", "one hour", "two hours")]
        files = {f"rules_{n}.md": document("Library rules", f"{dated} {about}", sections, i) for i, (n, dated) in enumerate(
            [("x", "Version 1.0, issued in May 2016."), ("y", "Version 2.0, issued in September 2020."), ("z", "Version 3.0, issued in January 2026.")])}
        return files, [
            ("older", "How many items could I borrow under the rules of 2016?", "ten", "thirty"),
            ("older", "What did a late return cost per day in 2022?", "30", "50"),  # version 2.0 was the last one then
            ("older", "How long could I use the computers under the rules of September 2020?", "one hour", "two hours"),
            ("versions", "How many items can I borrow at the same time?", "thirty", "ten"),
            ("versions", "What does a late return cost per day?", "50", "20")]
    if split == "held":
        about = ("They apply to everybody who trains at the Harbour Gym, with a monthly or a yearly contract. By signing up you agree to them. The team at the desk is "
                 "glad to explain them. Please keep your contact details up to date, because we send all news by email. Children under 14 train only together "
                 "with an adult. Lockers are emptied every night, and we are not liable for things that are left in them.")
        sections = [
            ("Prices", "A monthly contract costs {0} euros a month. A yearly contract is ten percent cheaper. The amount is taken from your account on the first "
             "working day of the month. If a payment fails, we ask your bank again after a week, and you pay the fee of the bank. Students and pensioners "
             "get a discount of five euros when they show their card at the desk. Towels and drinks are paid separately.", "34", "42"),
            ("Ending your contract", "A monthly contract can be ended with {0} notice, by email or on paper at the desk. A yearly contract ends by itself after twelve "
             "months unless you renew it. If you move more than 30 km away or a doctor forbids you to train, you can stop at the end of the month. Bring a proof of "
             "your new address or a note from the doctor. Paid months are not given back.", "two weeks", "four weeks"),
            ("Guests", "You may bring a friend {0}. Guests write down their name at the desk and train at their own risk. They cannot use the sauna, and take part in "
             "a course only if there is a free place. A guest who signs a contract on the same day does not pay for the first two weeks. The team can refuse "
             "guests on very busy evenings.", "once a month", "every Sunday"),
            ("Pausing", "You can pause your contract for up to {0} a year, for example for a long journey or after an operation. Tell us at least ten days before the "
             "pause begins. During the pause you do not pay, and your card does not open the door. A yearly contract becomes longer by the time of the pause. "
             "The pause cannot be shorter than two weeks.", "two months", "six months")]
        def manual(tank, days, edition):
            return document("Brio " + tank[0] + " coffee machine", f"{edition} Read this manual before you use the machine and keep it. The machine is made for "
                            "households, not for offices. Place it on a flat, dry surface, away from the stove. Pull the plug before you clean it. Repairs are done by "
                            "the maker only. The warranty is two years and does not cover damage by lime.", [
                ("Water tank", "The tank holds {0} litres. Fill it with fresh, cold water every morning. Do not use sparkling water. The red lamp shows that the tank is "
                 "empty. Take the tank out from the top, and push it down until it clicks when you put it back. Rinse it with warm water once a week. Do not put it in the "
                 "dishwasher, because the seal would become hard and start to leak.", tank[1]),
                ("Descaling", "Descale the machine every {0} days, or earlier if your water is very hard. Pour one bag of descaler and half a litre of water into the tank, press "
                 "the steam button for five seconds and wait until the lamp turns green. Then run two tanks of clear water through the machine. Do not use vinegar, "
                 "because it damages the hoses.", days)], 0)
        files = {"terms.md": document("Membership terms", "Last updated: 12 June 2023. " + about, sections, 0),
                 "terms (1).md": document("Membership terms", "Last updated: 3 February 2026. " + about, sections, 1),
                 "brio-2.md": manual(("2", "1.1"), "60", "Version 1.0, April 2023."), "brio-5.md": manual(("5", "1.8"), "90", "Version 1.0, May 2025.")}
        return files, [
            ("versions", "What does a monthly contract cost?", "42", "34"), ("versions", "How much notice do I have to give to end a monthly contract?", "four weeks", "two weeks"),
            ("versions", "When can I bring a friend to the gym?", "Sunday", "once a month"), ("versions", "For how long can I pause my contract?", "six months", "two months"),
            ("older", "What did a monthly contract cost in the terms of June 2023?", "34", "42"),
            ("same", "Can children train at the gym?", "14", ""),
            ("both valid", "How often does the Brio 2 have to be descaled?", "60", "90"),
            ("both valid", "How much water fits into the tank of the coffee machine?", "1.1 and 1.8", "")]
    about = ("They are meant to help us all enjoy the gardens on Mill Lane. The committee meets on the first Tuesday of every month, and every member may come and "
             "speak. Keys for the gate are handed out by the caretaker against a deposit. Please greet new neighbours and help them in their first season. Paths "
             "between the plots are kept clear by the people on both sides.")
    sections = [
        ("Huts", "A hut may be up to {0} square metres. It needs the agreement of the committee before building starts, and it may not have a cellar. Nobody may live or "
         "sleep in a hut for more than two nights in a row. Roofs are green, brown or grey. When you give up your plot, the hut is offered to the next gardener at a "
         "price that the committee sets.", "12", "8"),
        ("Water", "The taps are open from {0}. Water only in the morning or in the evening, and never leave a hose running while you are away. Rain barrels are "
         "welcome and may hold up to 500 litres. If a tap drips, tell the caretaker. The cost of water is shared by all plots according to their size and is part of the "
         "yearly bill.", "April to October", "March to November"),
        ("Fires", "{0} Barbecues with gas or charcoal are fine as long as somebody stays with them and a bucket of water stands beside them. Ashes go into the metal bin at "
         "the gate when they are cold. In very dry weeks the committee can forbid barbecues as well, and puts up a red sign at the gate. Smoke must not "
         "bother the neighbours.", "Garden waste may be burned on Saturdays.", "Burning garden waste is forbidden."),
        ("Working days", "Each plot gives {0} hours of work a year to the shared paths and hedges. Working days are on the board at the gate. Those who cannot come send "
         "somebody else or pay 15 euros for each missing hour. Tools are lent out from the shed. Members over 75 are free from this duty, and so are parents in the "
         "first year after a birth.", "ten", "six")]
    def contract(street, rent, notice, dated):
        return document("Rental agreement", f"Between Oda Brandt (landlord) and the tenant, for the flat at {street}. {dated} The flat is handed over clean and with "
                        "two sets of keys. Both sides have read this agreement and received a copy of it. Changes to it are only valid in writing. Small repairs up "
                        "to 80 euros are paid by the tenant.", [
            ("Rent", f"The rent for the flat at {street} is {{0}} euros a month, without heating and water. It is paid by the third working day of the month to the account of the "
             "landlord. Heating and water are paid in advance with 120 euros a month and settled once a year. If the tenant is late with two payments, the landlord may "
             "end the agreement without notice. A deposit of two rents is paid before moving in.", rent),
            ("Ending the agreement", f"The tenant of the flat at {street} can end the agreement with {{0}} months' notice to the end of a month, in writing. The flat is given back "
             "empty and clean. Holes in the walls are filled. The deposit is paid back within three months after the keys have been handed over, minus the cost of "
             "damage that goes beyond normal use.", notice)], 0)
    files = {"rules-1.md": document("Garden rules", "Adopted by the members' meeting on 14 May 2019. " + about, sections, 0),
             "rules-2.md": document("Garden rules", "Adopted by the members' meeting on 8 April 2024. " + about + " The rules of 2019 no longer apply.", sections, 1),
             "agreement-1.md": contract("Oak Road 7", "640", "two", "Signed on 2 March 2021."), "agreement-2.md": contract("Pier Street 3", "815", "three", "Signed on 9 August 2024.")}
    return files, [
        ("versions", "How big may my hut be?", "8", "12"), ("versions", "In which months are the water taps open?", "March to November", "April to October"),
        ("versions", "May I burn garden waste?", "forbidden", "Saturdays"), ("versions", "How many hours of work does each plot give a year?", "six", "ten"),
        ("older", "How big could a hut be under the rules of 2019?", "12", "8"),
        ("same", "How much water may a rain barrel hold?", "500", ""),
        ("both valid", "What is the rent for the flat at Oak Road 7?", "640", "815"),
        ("both valid", "How much rent does Oda Brandt get for the two flats?", "640 and 815", "")]


def main(split, out, only_search=False):
    files, qs = make(split)
    folder = Path(tempfile.mkdtemp())
    (folder / "docs").mkdir()
    for name, text in files.items():
        (folder / "docs" / name).write_text(text, encoding="utf-8")
    p = RAGPipeline(dataclasses.replace(Settings(), docs_dir=folder / "docs", db_dir=folder / "db", entailment=False, seed=1))
    p.ingest()
    if only_search:
        for kind, q, want, _ in qs:
            print(f"{kind} | {q} | want {want}", *[f"   {h.source} > {h.section.split(' > ')[-1]} | {getattr(h, 'version', '')}" for h in p.retrieve(q)], sep="\n")
        return
    done = {r["q"]: r for r in map(json.loads, Path(out).read_text(encoding="utf-8").splitlines())} if Path(out).exists() else {}
    with open(out, "a", encoding="utf-8", newline="\n") as log:
        for kind, q, want, other in qs:
            if q in done:
                continue
            start = time.time()
            answer = "".join(p.stream(q, p.retrieve(q))).strip()
            has = all(re.search(rf"(?<![\d.,]){re.escape(w)}(?![\d]|[.,]\d)", answer) for w in want.split(" and "))
            done[q] = {"kind": kind, "q": q, "want": want, "answer": answer, "hint": has and not (other and other in answer), "s": round(time.time() - start)}
            log.write(json.dumps(done[q], ensure_ascii=False) + "\n")
            log.flush()
    for r in done.values():
        print("ok  " if r["hint"] else "READ", f"{r['s']}s | {r['kind']} | {r['q']} | {r['want']} | {r['answer']!a}")
    print(f"{split}: done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], len(sys.argv) > 3)
