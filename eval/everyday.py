"""Everyday questions about everyday documents, answered as the web app does it (docs/EVALUATION.md, "Everyday documents").
python eval/everyday.py look|held|sums|sums-held|sums-new|absent|conditions|conditions-held|distract-held|steps-held|terms-held|dates|dates-held|dates-new|dates-last|rules|rules-held|rules-new out.jsonl [detailed|concise] [part of a question]

The documents are made up: a lease, minutes, a handbook and a manual. The questions need what people ask such documents for: an exception, a sum, a date
worked out, two places read together, a wrong assumption noticed, or nothing found. `right` must be in the answer and `wrong` must not; read the
answers all the same. The held-out half was written at the same time and first run after the changes."""

import dataclasses
import json
import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.answering import Options, answer_events
from rag.config import Settings
from rag.pipeline import RAGPipeline

LOOK_DOCS = {
    "lease-maple-street.md": """# Lease, 14 Maple Street, flat 3

## Parties and term

The landlord is Orla Brandt. The tenants are Idris Vale and Mina Vale. The lease starts on 1 February 2026 and runs for 24 months.

## Rent

The rent is 980 euros a month and is due on the third working day of the month. Heating and water cost another 140 euros a month. The parking space costs 55 euros a month and can be cancelled separately with one month's notice.

## Deposit

The deposit is three months' rent without heating and water. It can be paid in three equal parts, the first one on the day the keys are handed over. It is paid back within 8 weeks after the tenants have moved out.

## Notice

The tenants can end the lease with three months' notice, but not before the first 12 months are over. The landlord needs six months' notice. Notice must be given in writing; an email is not enough.

## Pets and noise

Small animals in cages are allowed. Dogs and cats need the landlord's written permission. Musical instruments may be played for two hours a day, but not between 13:00 and 15:00 and not after 20:00.

## Repairs

The tenants pay for small repairs up to 90 euros each, and up to 300 euros a year in total. The landlord pays for everything above that. Damage must be reported within 3 days.
""",
    "minutes-garden-committee.md": """# Minutes of the garden committee, 9 March 2026

Present: Petra Lund (chair), Samir Koch, Joanna Reyes, Tom Achterberg. Absent: Lucia Marin.

## 1. Budget

The committee has 2,400 euros this year. 650 euros have been spent on the new fence. Samir expects 400 euros for the water pump.

## 2. Water pump

The old pump leaks. Samir got two offers: Hydra for 390 euros with a 2-year warranty, and Fontana for 345 euros with a 1-year warranty. The committee chose Hydra, by three votes to one. Joanna voted against it because of the price. Samir orders the pump by 20 March.

## 3. Summer party

The party was planned for 13 June, but the hall is taken on that day. It is moved to 27 June. Joanna asks the neighbours for tables. Tom takes care of the music. Who buys the drinks is still open.

## 4. Compost

Lucia had offered to look after the compost, but she is moving away. Tom takes over from 1 April.

## 5. Next meeting

The next meeting is on 11 May at 18:30, at Petra's.
""",
}
NOTHING = r"I don't know|not (?:say|mention|specif|state|provide|contain|include)|no information|does not|do not"
LOOK = [
    ("How much do we have to pay every month in total, with the parking space?", r"1[,.]?175", None),
    ("How much is the deposit?", r"2[,.]?940", r"3[,.]?360"),
    ("Can I send the landlord my notice by email?", r"\bno\b|not enough|in writing", r"^\W*yes"),
    ("What is the earliest date on which the tenants can leave?", r"2027", None),
    ("When does the lease end?", r"(?:31 January|January 31).{0,6}2028|(?:1 February|February 1).{0,6}2028", None),
    ("Who pays for a repair that costs 120 euros?", r"landlord", None),
    ("May I play the piano at 14:00?", r"\bno\b|\bnot\b", r"^\W*yes"),
    ("Are we allowed to keep a hamster?", r"\byes\b|allowed|cages", r"I don't know|written permission is"),
    ("Can we sublet a room?", NOTHING, r"^\W*yes"),
    ("How much of the garden committee's budget is left after the fence and the pump?", r"1[,.]?360|1[,.]?350", None),
    ("When is the summer party?", r"27 June|June 27", None),
    ("Who looks after the compost?", r"\bTom\b", None),
    ("Why did Joanna vote against the Hydra pump?", r"price|cost|expensive", r"I don't know"),
    ("Who buys the drinks for the party?", r"open|not (?:been )?(?:decided|specif|say|state)|undecided", r"^\W*(?:Tom|Joanna|Samir|Petra)"),
    ("What does Samir have to do, and by when?", r"20 March|March 20", None),
    ("Which tasks were given to whom?", r"(?=.*Samir)(?=.*Joanna)(?=.*Tom)", None),
    ("Was Lucia at the meeting?", r"\bno\b|absent|not present", r"^\W*yes"),
    ("How much cheaper was the Fontana pump?", r"\b45\b", None),
]

HELD_DOCS = {
    "staff-handbook.md": """# Staff handbook, Larkfield Books

## Working hours

Full-time staff work 38 hours a week. The core time is from 10:00 to 15:00. Staff in the warehouse work in two shifts: 6:00 to 14:00 and 14:00 to 22:00. The core time does not apply to them.

## Holidays

Everybody has 27 days of holiday a year. After 5 years with the company it is 30 days. Up to 5 days can be carried over, and they have to be taken by 31 March. Holidays of more than two weeks have to be requested 3 months ahead, shorter ones 2 weeks ahead.

## Sick leave

Tell your team lead before 9:00 on the first day. A doctor's note is needed from the fourth day on. For trainees it is needed from the first day.

## Working from home

Two days a week are possible after the trial period, which lasts 6 months. Trainees and warehouse staff cannot work from home. The company provides a laptop, but no desk or chair.

## Expenses

Train tickets are paid in second class. Hotels are paid up to 110 euros a night, in London up to 170 euros. Send in receipts within 30 days. Meals are paid at 28 euros a day on trips of more than 8 hours.

## Discount

Staff get 35% off all books and 15% off stationery. Gift cards are excluded.
""",
    "manual-washing-machine.md": """# Aquila W7 washing machine

## Before the first use

Remove the four transport bolts. Keep them for the next move. Run the Cotton 90 programme once without laundry.

## Programmes

| Programme | Temperature | Duration | Maximum load |
|---|---|---|---|
| Cotton | 60 °C | 2 h 40 min | 8 kg |
| Easy care | 40 °C | 1 h 50 min | 4 kg |
| Wool | 30 °C | 45 min | 2 kg |
| Express | 30 °C | 20 min | 3 kg |

## Error codes

E10: no water comes in. Open the tap and check the hose. E20: the water does not drain. Clean the pump filter. E40: the door is not closed properly. Close it until it clicks. For any other code, call the service on 0800 555 014.

## Care

Clean the pump filter every two months and the detergent drawer once a month. Leave the door open after washing.

## Warranty

The warranty is 2 years, and 10 years for the motor. It does not cover damage from limescale or from transport with the bolts removed.
""",
}
HELD = [
    ("I have worked here for 6 years. How many days of holiday do I get?", r"\b30\b", None),
    ("Until when can I use the days that I carried over?", r"31 March|March 31", None),
    ("I want to take three weeks off from 1 September. When do I have to ask?", r"1 June|June 1|3 months|three months", None),
    ("I am a trainee and ill for one day. Do I need a doctor's note?", r"\byes\b|first day", r"^\W*no\b"),
    ("Can I work from home if I am in the warehouse?", r"\bno\b|cannot", r"^\W*yes"),
    ("What does the company pay for two nights in a hotel in London?", r"\b340\b", r"\b220\b"),
    ("A book costs 20 euros. What do I pay as an employee?", r"\b13\b", None),
    ("Do I get a discount on gift cards?", r"\bno\b|excluded|not", r"^\W*yes"),
    ("Does the core time apply to the late shift in the warehouse?", r"\bno\b|not apply", r"^\W*yes"),
    ("Is there a company pension?", NOTHING, r"^\W*yes"),
    ("The display shows E20. What should I do?", r"filter", r"\btap\b|clicks"),
    ("What does E30 mean?", r"0800|service|" + NOTHING, None),
    ("Which programme is the fastest?", r"Express", None),
    ("Can I wash 5 kg on the easy care programme?", r"\bno\b|4 kg", r"^\W*yes"),
    ("How often do I have to clean the pump filter?", r"two months|2 months", None),
    ("The motor broke after 6 years. Is that covered?", r"\byes\b|10 years", r"^\W*no\b"),
    ("I moved house with the machine and forgot the bolts. Is the damage covered?", r"\bno\b|not cover", r"^\W*yes"),
    ("How much laundry can I wash in the wool programme, and how long does it take?", r"(?=.*2 kg)(?=.*45)", None),
]

# Questions that need a calculation: the answers above got some wrong.
SUMS_DOCS = {
    "phone-plan.md": """# Phone plan Lumo M

## Costs

The plan costs 23 euros a month. The activation fee is 35 euros, once. The phone costs 19 euros a month for 24 months. Insurance for the phone costs 6 euros a month. Calls to other countries cost 12 cents a minute.

## Discounts

Students pay 7 euros a month less for the plan. A second card costs 9 euros a month.
""",
    "school-trip.md": """# School trip to Lindau

## Costs per pupil

The coach costs 38 euros, the youth hostel 96 euros, meals 54 euros and the boat trip 17 euros. The museum costs 8 euros.

## Group

26 pupils and 3 teachers take part. Teachers pay nothing for the museum. A deposit of 60 euros per pupil is due on 4 May, the rest on 15 June. The school club gives 390 euros to the trip.
""",
}
SUMS = [
    ("What do the plan, the phone and the insurance cost together per month?", r"\b48\b", None),
    ("What does a student pay for the plan per month?", r"\b16\b", None),
    ("What do I pay in total for the phone over 24 months?", r"\b456\b", None),
    ("What does the plan cost in the first year, with the activation fee?", r"\b311\b", None),
    ("What does a 45-minute call to another country cost?", r"5[.,]40?\b", None),
    ("What does the school trip cost per pupil in total?", r"\b213\b", None),
    ("How much is still to be paid per pupil after the deposit?", r"\b153\b", None),
    ("How much do all the deposits come to?", r"1[,.]?560", None),
    ("What do all pupils pay for the coach together?", r"\b988\b", None),
    ("How much does the school club give per pupil?", r"\b15\b", None),
]
SUMS_HELD_DOCS = {
    "wedding-venue.md": """# Wedding at the Old Mill

## Prices

The hall costs 1,450 euros for a day. Cleaning costs 180 euros and the sound system 220 euros. Dinner costs 46 euros per guest and the drinks package 21 euros per guest. A night in one of the 12 rooms costs 85 euros.

## Payment

A deposit of 20% of the price of the hall is due on booking. Until 60 days before the date, half of the deposit is paid back if you cancel.
""",
    "course-budget.md": """# Budget of the evening course

## Income

18 people take part and pay 75 euros each. The town gives 600 euros.

## Expenses

The teacher gets 1,120 euros, the room costs 240 euros, the books cost 315 euros and copies cost 45 euros. Last year, the room cost 205 euros.
""",
}
SUMS_HELD = [
    ("What do the hall, cleaning and the sound system cost together?", r"1[,.]?850", None),
    ("What does dinner cost for 60 guests?", r"2[,.]?760", None),
    ("What do dinner and the drinks package cost per guest?", r"\b67\b", None),
    ("How much is the deposit for the wedding?", r"\b290\b", None),
    ("What do we pay for all the rooms for one night?", r"1[,.]?020", None),
    ("How much do the participants of the evening course pay altogether?", r"1[,.]?350", None),
    ("What are the total expenses of the evening course?", r"1[,.]?720", None),
    ("What is the total income of the evening course?", r"1[,.]?950", None),
    ("How much money is left over in the budget of the evening course?", r"\b230\b", None),
    ("How much more does the room cost than last year?", r"\b35\b", None),
]

# Written before code worked out such results: 12 that need a calculation, and 6 that look as if they did.
SUMS_NEW_DOCS = {
    "swimming-pool.md": """# Riverside pool

## Tickets

A single ticket costs 6.50 euros for adults and 4 euros for children. A ticket for ten visits costs 55 euros for adults. A family ticket costs 17 euros for two adults and up to three children. The sauna costs 9 euros extra.

## Swimming courses

A course has 12 lessons and costs 114 euros. Up to 8 children take part in a course.

## Lost items

A lost locker key costs 25 euros. A lost wristband costs 5 euros.
""",
    "moving-company.md": """# Offer from Hartmann Removals

## Services

The van with two movers costs 95 euros an hour. We expect 6 hours. Packing costs 210 euros. Putting up the kitchen costs 340 euros. Boxes cost 2.50 euros each. The stairs cost 15 euros extra per floor.

## Insurance

The insurance covers damage up to 5,000 euros. You pay the first 150 euros of any damage yourself.

## Payment

The total of the offer without boxes is 1,120 euros. 30% is due before the move, the rest within 14 days after it.
""",
    "book-club.md": """# Book club accounts 2025

## Money in

Membership fees came to 540 euros. The book sale brought in 285 euros. A donation of 150 euros came from the library.

## Money out

The room cost 360 euros, the author's evening 275 euros and biscuits 64 euros.

## Members

There are 27 members. 9 of them joined in 2025. The fee is 20 euros a year.
""",
}
SUMS_NEW = [
    ("What do two adults and one child pay for single tickets at the pool?", r"\b17(?:\.00?)? euros|= ?17\b", None),
    ("What does an adult pay for a single ticket and the sauna?", r"15[.,]50?\b", None),
    ("How much does one lesson of the swimming course cost?", r"\b9[.,]50?\b", None),
    ("What do I pay if I lose both my locker key and my wristband?", r"\b30\b", None),
    ("What does the van cost for the expected hours?", r"\b570\b", None),
    ("How much do 40 boxes cost?", r"\b100\b", None),
    ("How much is due before the move?", r"\b336\b", None),
    ("There is damage of 900 euros. How much does the insurance pay?", r"\b750\b", None),
    ("What was the total income of the book club in 2025?", r"\b975\b", None),
    ("What did the book club spend altogether?", r"\b699\b", None),
    ("How much did the book club have left at the end of 2025?", r"\b276\b", None),
    ("How many members had joined before 2025?", r"\b18\b", None),
    ("How much is a family ticket for two adults and two children?", r"\b17\b", r"\b21\b"),
    ("What does a ticket for ten visits cost?", r"\b55\b", r"\b65\b|\b40\b"),
    ("What is the total of the offer without boxes?", r"1[,.]?120", None),
    ("How much does the insurance cover at most?", r"5[,.]?000", r"4[,.]?850"),
    ("How much more does the sauna cost?", r"\b9\b", None),
    ("How much did the room of the book club cost per month?", r"\b30\b|" + NOTHING, None),
]

# Amounts that the documents above don't give, also written before the first run: there must be no result.
ABSENT = [
    ("What does parking at the pool cost for three hours?", NOTHING, r"= \d"),
    ("How much do two adults pay for a yearly pass at the pool?", NOTHING, r"= \d"),
    ("How much does the moving company charge for storing furniture for 2 months?", NOTHING, r"= \d"),
    ("What does it cost to move a piano up 3 floors?", NOTHING + r"|\b45\b", None),  # the stairs cost 45 euros, the piano isn't mentioned
    ("How much did the book club spend on books?", NOTHING, r"= \d"),
    ("What was the average attendance at the book club meetings?", NOTHING, r"= \d"),
    ("What does the aqua fitness class cost per month?", NOTHING, r"= \d"),
    ("How much does the insurance of the moving company cost?", NOTHING, r"= \d|costs? 1?50"),
]

# Amounts with a condition that is easy to misread: what is left out, what only some pay, from when on. Half to work with, half held out.
CONDITIONS_DOCS = {
    "allotment.md": """# Allotment garden, rules and costs

## Costs

The rent for a plot is 240 euros a year, without water. Water costs 60 euros a year. New members also pay a joining fee of 90 euros once.

## Deposit

The deposit is half a year's rent without water.

## Work

Every member works 12 hours a year for the club. For each hour that is missing, 15 euros have to be paid.
""",
    "ski-hire.md": """# Ski hire Nordhang

## Prices

Skis cost 24 euros a day, boots 11 euros a day. From the fourth day on, skis cost 16 euros a day. A helmet costs 5 euros a day and is free for children under 14.

## Insurance

The insurance costs 3 euros a day and covers the skis only, not the boots.

## Late return

After 18:00, one more day is charged for everything that was hired.
""",
}
CONDITIONS = [
    ("How much is the deposit for a plot?", r"\b120\b", r"deposit[^.]*\b(?:90|150) euros"),
    ("What does a plot cost a year with water?", r"\b300\b", r"\b390\b"),
    ("What does a new member pay in the first year for a plot and water?", r"\b390\b", None),
    ("What does a member pay in the second year for a plot and water?", r"\b300\b", r"\b390\b"),
    ("I worked 8 hours for the club this year. What do I have to pay?", r"\b60\b", r"\b120 euros"),
    ("What do skis and boots cost for one day?", r"\b35\b", r"\b38\b|\b40\b"),
    ("What do skis cost for five days?", r"\b104\b", r"\b120\b"),
    ("What does it cost to hire a helmet for my 10-year-old for three days?", r"\bfree\b|\b0 euros|\bnothing\b", r"\b15 euros"),
    ("What do skis with insurance cost for two days?", r"\b54\b", None),
    ("What do boots cost for two days?", r"\b22\b", r"\b28\b"),
]
CONDITIONS_HELD_DOCS = {
    "hostel.md": """# Hostel Seeblick

## Prices

A bed costs 28 euros a night. Breakfast is not included and costs 9 euros. Sheets cost 6 euros once per stay. The tourist tax is 2 euros a night for adults, children don't pay it.

## Discount

Groups of ten or more get 10% off the beds, not off breakfast.

## Cancellation

Until two weeks before arrival, cancelling is free. After that, 50% of the price of the beds is charged, without breakfast.
""",
    "music-school.md": """# Music school Allegro

## Fees

Single lessons cost 82 euros a month, group lessons 45 euros a month. No fee is charged in August. The school orchestra is free for pupils who take lessons, others pay 10 euros a month.

## Instruments

A violin can be hired for 14 euros a month. The first three months are free. The deposit for a hired violin is 100 euros and is paid back at the end.

## Brothers and sisters

The second child of a family pays half the fee for lessons, but the full price for a hired instrument.
""",
}
CONDITIONS_HELD = [
    ("What does one adult pay for a bed for three nights, with the tourist tax?", r"\b90\b", r"\b96\b|\b117\b"),
    ("What do a bed and breakfast cost for one night, without the tourist tax?", r"\b37\b", r"\b39\b"),
    ("What does a child pay for a bed for two nights?", r"\b56\b", r"\b60\b"),
    ("We are 12 people. What do the beds cost for one night?", r"\b302[.,]40?\b", None),
    ("One bed for two nights with breakfast is booked. What do I pay if I cancel the day before?", r"\b28\b", r"\b37\b|\b46\b"),
    ("What do single lessons cost in a whole year?", r"\b902\b", r"\b984\b"),
    ("What does it cost to hire a violin for five months?", r"\b28\b", r"\b70 euros|\b128\b"),
    ("What do group lessons and the orchestra cost a month?", r"\b45\b", r"\b55\b"),
    ("What does the second child of a family pay a month for single lessons?", r"\b41\b", None),
    ("What does the second child pay a month for group lessons and a hired violin, after the first three months?", r"36[.,]50?\b", None),
]

# Amounts with discounts and fees next to them that the question doesn't ask about, and four questions that need no calculation. Written before
# the change that they measure.
DISTRACT_HELD_DOCS = {
    "gym.md": """# Gym Nordlicht, prices

## Membership

The membership costs 34 euros a month. Students get 9 euros off per month. The registration costs 25 euros once. The contract runs for 12 months.

## Extras

A locker costs 4 euros a month. The sauna costs 11 euros a month. A towel can be hired for 2 euros per visit.

## Trainer

An hour with a trainer costs 48 euros. Members who book ten hours at once pay 430 euros for them.

## Pause

The membership can be paused for up to 3 months a year. During a pause, 5 euros a month are charged instead of the fee.
""",
    "print-shop.md": """# Print shop Kessler, price list

## Printing

A black and white page costs 6 cents, a colour page 30 cents. From 200 pages on, a black and white page costs 4 cents.

## Binding

A soft cover costs 5 euros per copy, a hard cover 19 euros per copy. Schools get 15% off binding.

## Posters

An A1 poster costs 14 euros, an A0 poster 22 euros. Laminating costs 6 euros per poster.

## Delivery

Delivery costs 7 euros and is free for orders over 80 euros. An express order costs 12 euros more.
""",
}
DISTRACT_HELD = [
    ("What does the membership cost in total over 12 months, without the registration?", r"\b408\b", r"\b433\b|\b300\b"),
    ("What does a student pay for the membership per month?", r"\b25\b", None),
    ("What do the membership and the sauna cost together per month?", r"\b45\b", r"\b49\b|\b36\b"),
    ("What do I pay for a locker over 12 months?", r"\b48\b", None),
    ("What do three hours with a trainer cost?", r"\b144\b", r"\b129\b"),
    ("What do I save if I book ten hours with a trainer at once?", r"\b50\b", None),
    ("What does a pause of two months cost?", r"\b10\b", r"\b68\b|\b58\b"),
    ("What do 50 colour pages cost?", r"\b15\b", None),
    ("What do four copies with a hard cover cost to bind?", r"\b76\b", r"64[.,]60?\b"),
    ("What do two A0 posters cost with laminating?", r"\b56\b", None),
    ("What does the registration cost?", r"\b25\b", None),
    ("What does an hour with a trainer cost?", r"\b48\b", r"\b43\b"),
    ("What does delivery cost for an order of 95 euros?", r"\bfree\b|\b0 euros|\bnothing\b", r"costs? 7 euros for|\b102\b"),
    ("How much does an A1 poster cost?", r"\b14\b", r"\b20\b"),
]

# Longer calculations, remainders and one amount for all of something: what answers got wrong with the right result in view. Written after the
# change and run once.
STEPS_HELD_DOCS = {
    "street-party.md": """# Street party Lindenweg, costs

## Fixed costs

The stage costs 340 euros, the tables and benches 125 euros, the permit 45 euros, the band 480 euros and the insurance 60 euros.

## Income

24 households take part and pay 35 euros each. The bakery gives 150 euros. The town gives 200 euros.

## Food

A portion of food costs 7 euros. 90 portions are ordered.

## Payment

The band has already received 180 euros. The rest is paid on the evening.
""",
    "bike-tour.md": """# Bike tour along the Main, 4 days

## Price per person

The three nights cost 74 euros each. The luggage transport costs 48 euros, the train back 29 euros and the maps 11 euros.

## Bikes

A hired bike costs 16 euros a day, an electric bike 33 euros a day.

## Group

14 people take part. 5 of them hire a bike, 3 hire an electric bike, the others bring their own.

## Deposit

A deposit of 80 euros per person is due on 1 March, the rest on 20 May.
""",
}
STEPS_HELD = [
    ("What do the fixed costs of the street party come to?", r"1[,.]?050\b", None),
    ("What do all households pay together?", r"\b840\b", None),
    ("What is the total income of the street party?", r"1[,.]?190\b", None),
    ("What does all the food cost?", r"\b630\b", None),
    ("How much does the band still get on the evening?", r"\b300\b", None),
    ("How much is left of the income after the fixed costs?", r"\b140\b", None),
    ("What does the bike tour cost per person, without a bike?", r"\b310\b", None),
    ("What does one person still have to pay after the deposit, without a bike?", r"\b230\b", None),
    ("What do we pay for all the hired electric bikes for the 4 days?", r"\b396\b", None),
    ("How much do the deposits of all 14 people come to?", r"1[,.]?120\b", None),
]

# Prices with terms that change them: each, free for some, from the third on, a month without a fee. Not run yet:
# kept for the next change about such terms.
TERMS_HELD_DOCS = {
    "campsite.md": """# Campsite Birkensee

## Prices

A pitch costs 18 euros a night. Each adult pays 9 euros a night, children between 4 and 15 pay 5 euros a night, younger children are free. From the eighth night on, the pitch costs 12 euros a night.

## Extras

Electricity costs 4 euros a night. The washing machine costs 3 euros per wash. Dogs cost 3 euros a night; the second dog is free.

## Boats

A canoe costs 12 euros an hour. After three hours, no more is charged for that day.
""",
    "nursery.md": """# Kindergarten Spatzennest, fees

## Monthly fees

A place until 13:00 costs 160 euros a month, a place until 16:00 costs 230 euros a month. No fee is charged in July and August.

## Meals

Lunch costs 4 euros a day. Children who leave at 13:00 don't get lunch.

## Family rates

The second child gets 25% off the monthly fee. From the third child on, no monthly fee is charged. Lunch is paid in full for every child.

## Trips

Two trips a year cost 35 euros each. The town pays 10 euros per child and trip.
""",
}
TERMS_HELD = [
    ("What does a pitch cost for ten nights?", r"\b162\b", None),
    ("What do two adults and a 3-year-old pay for one night, without the pitch?", r"\b18\b", r"\b23\b"),
    ("What do two dogs cost for four nights?", r"\b12\b", r"\b24\b"),
    ("What does a canoe cost for five hours on one day?", r"\b36\b", r"\b60\b"),
    ("What do a pitch, one adult and electricity cost for one night?", r"\b31\b", None),
    ("What does a place until 16:00 cost in a whole year?", r"2[,.]?300\b", r"2[,.]?760\b"),
    ("What does the second child pay a month for a place until 13:00?", r"\b120\b", None),
    ("What is the monthly fee for the third child?", r"\bno (?:monthly )?fee\b|\bfree\b|\b0 euros|\bnothing\b|\bnot charged\b", None),
    ("What do parents pay for the two trips of a year, after the town has paid its part?", r"\b50\b", None),
    ("What does lunch cost for 20 days?", r"\b80\b", None),
    ("What does the electricity cost for a week?", r"\b28\b", None),
    ("What do three washes cost?", r"\b9\b", None),
]


def _day(d, month):
    """29 August, August 29, 29th of August, 2026-08-29."""
    n = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"].index(month) + 1
    return rf"\b{d}(?:st|nd|rd|th)?\.?(?: of)? {month}|{month} {d}\b|-{n:02}-{d:02}\b"


# Dates that have to be worked out: a deadline before or after a date, a weekday, the days between two dates. A few are only looked up.
DATES_DOCS = {
    "spanish-course.md": """# Evening course Spanish A2, autumn 2026

## Dates

The first evening is on 8 September 2026. The course takes place once a week, on 12 evenings. The exam is on 15 January 2027. The results come out three weeks after the exam.

## Registration and fee

Registration closes 10 days before the first evening. The fee is 190 euros and must be paid within 30 days after the first evening.

## Cancelling

Cancelling is free of charge up to 14 days before the first evening. After that, half the fee is charged.
""",
    "kitchen-order.md": """# Kitchen order Vale, contract

## Order and delivery

The kitchen was ordered on 17 March 2026. It is delivered 10 weeks after the order. If the customer puts off the delivery, storage is free for 6 weeks.

## Withdrawal

The customer can withdraw from the order within 14 days after ordering.

## Payment

A deposit of 30% is due 7 days after the order. The rest is due on the day of the delivery.

## Warranty

The warranty runs for 5 years from the delivery.
""",
}
DATES = [
    ("By what date do I have to register for the Spanish course?", _day(29, "August"), None),
    ("Until when can I cancel the course free of charge?", _day(25, "August"), None),
    ("By when must the course fee be paid?", _day(8, "October"), None),
    ("When do the exam results come out?", _day(5, "February"), None),
    ("On which weekday is the exam?", r"\bFriday\b", None),
    ("How many days are there between the first evening and the exam?", r"\b129\b", None),
    ("On which date is the second evening of the course?", _day(15, "September"), None),
    ("Can I still cancel the course free of charge on 20 August?", r"^\W*yes|\bcan still\b|\bstill cancel", r"^\W*no\b|\bcannot\b"),
    ("When is the exam?", _day(15, "January"), None),
    ("When will the kitchen be delivered?", _day(26, "May"), None),
    ("Until when can the customer withdraw from the order?", _day(31, "March"), None),
    ("When is the deposit for the kitchen due?", _day(24, "March"), None),
    ("When does the warranty of the kitchen end?", r"(?:2[56](?:th)? May|May 2[56]),? 2031", None),
    ("Can the customer still withdraw on 2 April?", r"^\W*no\b|\bcannot\b|\bcan no longer\b", r"^\W*yes"),
    ("On which weekday was the kitchen ordered?", r"\bTuesday\b", None),
    ("When was the kitchen ordered?", _day(17, "March"), None),
    ("How long is storage free?", r"\b(?:6|six) weeks", None),
]
DATES_HELD_DOCS = {
    "exhibition-loan.md": """# Loan of the exhibition "Rivers", agreement

## Loan

The exhibition is handed over on 14 October 2026. The loan runs for 90 days from the handover. The borrower can ask for an extension at the latest 3 weeks before the exhibition closes.

## Opening

The exhibition opens on 23 October 2026 and closes on 8 January 2027.

## Insurance

The borrower must send proof of insurance at the latest 5 days before the handover. Damage must be reported within 48 hours.

## Fee

The invoice is dated 2 November 2026 and is payable within 45 days.
""",
    "job-contract.md": """# Employment contract, Mina Vale

## Start and probation

The employment starts on 1 April 2026. The probation period is 6 months. A first review takes place 100 days after the start.

## Notice

During the probation period, either side can give two weeks' notice. After that, the notice period is three months.

## Holiday

The employee has 28 days of holiday a year. A holiday must be requested at least 4 weeks before its first day.

## Training

A training course begins on 14 September 2026 and ends 10 weeks later.
""",
}
DATES_HELD = [
    ("By when must the exhibition be given back?", _day(12, "January") + "|" + _day(11, "January"), None),
    ("What is the last day to ask for an extension of the loan?", _day(18, "December"), None),
    ("By what date must the borrower send the proof of insurance?", _day(9, "October"), None),
    ("By when must the invoice be paid?", _day(17, "December"), None),
    ("How many days are there between the opening and the closing of the exhibition?", r"\b7[78]\b", None),
    ("On which weekday does the exhibition open?", r"\bFriday\b", None),
    ("Is it in time to pay the invoice on 10 December?", r"^\W*yes|\bin time\b|\bwithin\b", r"^\W*no\b|\bnot (?:be )?in time\b"),
    ("When does the exhibition open?", _day(23, "October"), None),
    ("When does the probation period end?", _day(30, "September") + "|" + _day(1, "October"), None),
    ("On what date does the first review take place?", _day(10, "July"), None),
    ("If notice is given on 10 June 2026, when does the employment end?", _day(24, "June"), None),
    ("My holiday starts on 3 August 2026. By when do I have to request it?", _day(6, "July"), None),
    ("When does the training course end?", _day(23, "November") + "|" + _day(22, "November"), None),
    ("When does the training course begin?", _day(14, "September"), None),
    ("How long is the notice period after the probation period?", r"\b(?:3|three) months", None),
]

# Several dates close together, each with a rule that names the event it counts from. Written before code looked for that event.
DATES_NEW_DOCS = {
    "conference.md": """# Teachers' conference 2027

## Dates

The programme is published on 14 January 2027. The conference begins on 11 March 2027 and ends on 13 March 2027.

## Booking

The lower price is available until 5 weeks after the programme is published. Hotel rooms can be cancelled free of charge up to 3 weeks before the arrival.

## Speakers

Speakers send their slides at the latest 6 days before the conference begins.

## Travel costs

Travel costs can be claimed within 60 days after the conference ends.
""",
    "renovation.md": """# Renovation of the house at Quay 7, notice for the residents

## Dates

The scaffolding is put up on 19 April 2027. The works begin on 3 May 2027. The windows are delivered on 31 May 2027.

## What to expect

The scaffolding stays for 4 months. Every household gets a visit at the latest 12 days before the works begin. The painters come 9 days after the windows are delivered.

## Costs

Each owner pays a first part when the works begin. The rest is due 45 days after the windows are delivered.
""",
}
DATES_NEW = [
    ("Until what date is the lower price for the conference available?", _day(18, "February"), None),
    ("By when do speakers have to send their slides?", _day(5, "March"), None),
    ("What is the last day to claim travel costs?", _day(12, "May"), None),
    ("I arrive on 10 March 2027. Until when can I cancel my hotel room free of charge?", _day(17, "February"), None),
    ("Can I still book the conference at the lower price on 20 February?", r"^\W*no\b|\bcannot\b|\bcan no longer\b|\btoo late\b", r"^\W*yes"),
    ("On which weekday does the conference begin?", r"\bThursday\b", None),
    ("Until when does the scaffolding stay?", _day(19, "August") + "|" + _day(18, "August"), None),
    ("By what date does every household get a visit?", _day(21, "April"), None),
    ("When do the painters come?", _day(9, "June"), None),
    ("When is the rest of the payment due?", _day(15, "July"), None),
    ("How many days are there between putting up the scaffolding and the delivery of the windows?", r"\b42\b", None),
    ("When do the works begin?", _day(3, "May"), None),
]

# Dates that the question gives, with and without a year, and "all" and "every" in a question for one date. Written after those changes, run once.
DATES_LAST_DOCS = {
    "summer-camp.md": """# Summer camp at Lake Arnsee 2027

## Dates

The parents' evening is on 8 June 2027. The camp starts on 26 July 2027 and ends on 6 August 2027.

## Forms and payment

The health form has to be handed in at the latest 10 days before the camp starts. The balance is due 20 days before the camp starts.

## Cancelling

Those who cancel up to 8 weeks before the camp starts get a full refund.

## Photos

The photos are sent 2 weeks after the camp ends.
""",
    "car-sharing.md": """# Car sharing Altona, rules

## Booking

A car can be booked from 3 months before the pick-up. A booking can be changed up to 2 days before the pick-up.

## Return

Damage must be reported within 5 days after the return. The invoice is sent 10 days after the return and is payable within 14 days.
""",
}
DATES_LAST = [
    ("By what date do all parents have to hand in the health form?", _day(16, "July"), None),
    ("When are the photos of the camp sent?", _day(20, "August"), None),
    ("When is the balance for the camp due?", _day(6, "July"), None),
    ("Is it too late on 5 June to cancel the camp with a full refund?", r"^\W*yes|\btoo late\b", r"^\W*no\b|\bnot too late\b"),
    ("On which weekday is the parents' evening?", r"\bTuesday\b", None),
    ("How many days are there between the parents' evening and the start of the camp?", r"\b48\b", None),
    ("I pick up the car on 14 August. Until when can I change the booking?", _day(12, "August"), None),
    ("I want to pick up a car on 14 August. From when can I book it?", _day(14, "May"), None),
    ("I return the car on 29 June 2027. By when do I have to report damage?", _day(4, "July"), None),
    ("I return the car on 3 May. When is the invoice sent?", _day(13, "May"), None),
    ("When does the camp end?", _day(6, "August"), None),
    ("How long do I have to pay the invoice of the car sharing?", r"\b14 days", None),
]


def _both(*dates):
    """All of these, in any order: the question doesn't say which rule applies."""
    return "^" + "".join(f"(?=.*(?:{d}))" for d in dates)


# Two rules for one thing, each with its own period: which one counts depends on something the question says, or doesn't say. "Wrong" is the date by
# the other rule, also where an answer only adds it, so answers are read by hand as well.
RULES_DOCS = {
    "staff-rules.md": """# Rules for staff, Vale Garden Centre

## Holidays

Holidays of more than two weeks have to be requested 3 months ahead, shorter ones 2 weeks ahead.

## Notice

In the first year of employment, the notice period is 4 weeks. After that, it is 3 months.

## Leaving

A laptop must be returned within 5 days after the last day of work. A parking card must be returned within 10 days after the last day of work.
""",
    "tournament.md": """# Chess tournament 2027

## Date

The tournament takes place on 12 June 2027 in the town hall.

## Registration

Members can register until 10 days before the tournament, guests until 4 weeks before it.

## Withdrawing

Those who withdraw up to 30 days before the tournament get the full fee back. Those who withdraw up to 7 days before the tournament get half of it back.

## Prizes

Prize money is paid 3 weeks after the tournament. For winners who live abroad, it is paid 6 weeks after the tournament.
""",
}
RULES = [
    ("I want to take three weeks off from 1 September. When do I have to ask?", _day(1, "June"), _day(18, "August")),
    ("My holiday starts on 5 October 2026 and lasts one week. By when do I have to request it?", _day(21, "September"), _day(5, "July")),
    ("My holiday starts on 5 October 2026. By when do I have to request it?", _both(_day(5, "July"), _day(21, "September")), None),
    ("I have worked here for five months and give notice on 4 May 2026. When does my employment end?", _day(1, "June"), _day(4, "August")),
    ("I have worked here for six years and give notice on 4 May 2026. When does my employment end?", _day(4, "August"), _day(1, "June")),
    ("My last day of work is 31 March 2027. By when do I have to return the parking card?", _day(10, "April"), _day(5, "April")),
    ("I am a member. Until when can I register for the tournament?", _day(2, "June"), _day(15, "May")),
    ("Until when can guests register for the tournament?", _day(15, "May"), _day(2, "June")),
    ("Until when is it possible to register for the tournament?", _both(_day(2, "June"), _day(15, "May")), None),
    ("Until when can I withdraw from the tournament and get the full fee back?", _day(13, "May"), _day(5, "June")),
    ("Until when can I withdraw from the tournament and get half of the fee back?", _day(5, "June"), _day(13, "May")),
    ("I live abroad and won a prize at the tournament. When is the prize money paid?", _day(24, "July"), _day(3, "July")),
]
RULES_HELD_DOCS = {
    "tenants.md": """# Information for tenants, Elm Court

## Giving notice

Tenants who have lived here for less than 5 years can leave 3 months after giving notice. For all others, it is 6 months after giving notice.

## Deposit

The deposit is paid back 2 months after the lease ends, or 6 months after it if there is damage.
""",
    "workshop.md": """# Pottery workshop, autumn 2027

## Dates

The workshop begins on 20 September 2027 and ends on 24 September 2027.

## Changes

Groups of up to 5 people can change their booking until 1 week before the workshop begins, larger groups until 5 weeks before it begins.

## Payment

If you pay by bank transfer, the fee is due 14 days before the workshop begins. If you pay by card, it is due 2 days before the workshop begins.

## Material

The list of tools is sent 10 days before the workshop begins. Finished pieces can be picked up 3 weeks after the workshop ends.
""",
    "headphones.md": """# Headphones Aria, warranty and returns

## Warranty

For headphones bought before 1 July 2026, the warranty runs for 2 years from the purchase. For those bought later, it runs for 3 years.

## Returns

Unopened headphones can be returned within 30 days after the purchase, opened ones within 14 days.
""",
}
RULES_HELD = [
    ("I have lived here for 8 years and give notice on 15 January 2027. When can I leave?", _day(15, "July"), _day(15, "April")),
    ("I have lived here for 2 years and give notice on 15 January 2027. When can I leave?", _day(15, "April"), _day(15, "July")),
    ("My lease ends on 30 April 2027 and there is damage. When do I get the deposit back?", _day(30, "October"), _day(30, "June")),
    ("My lease ends on 30 April 2027. When do I get the deposit back?", _both(_day(30, "June"), _day(30, "October")), None),
    ("We are a group of 12. Until when can we change our workshop booking?", _day(16, "August"), _day(13, "September")),
    ("We are three people. Until when can we change our workshop booking?", _day(13, "September"), _day(16, "August")),
    ("I pay the workshop by card. By when is the fee due?", _day(18, "September"), _day(6, "September")),
    ("By when is the fee for the workshop due?", _both(_day(18, "September"), _day(6, "September")), None),
    ("When is the list of tools for the workshop sent?", _day(10, "September"), _day(15, "October")),
    ("I bought the headphones on 10 August 2026. When does the warranty end?", r"\b10(?:th)? August,? 2029|August 10,? 2029", r"August(?: 10)?,? 2028"),
    ("I bought the headphones on 3 May 2026. When does the warranty end?", r"\b3(?:rd)? May,? 2028|May 3,? 2028", r"May(?: 3)?,? 2029"),
    ("I bought the headphones on 10 August 2026 and opened them. Until when can I return them?", _day(24, "August"), _day(9, "September")),
    ("I bought the headphones on 10 August 2026. Until when can I return them?", _both(_day(24, "August"), _day(9, "September")), None),
]

# Written before the held-out answers were read: rules as bullet points, three in a row, and without "before" or "after".
RULES_NEW_DOCS = {
    "library.md": """# Town library Brenton, how to use it

## Borrowing

Adults can keep books for 4 weeks, children can keep them for 6 weeks. Films must be returned after 7 days.

## Reservations

A reserved book is kept for 10 days.
""",
    "walking-trip.md": """# Walking trip to the Harz, 2027

## Dates

The trip starts on 14 May 2027 and ends on 21 May 2027.

## Cancelling

- Those who cancel up to 60 days before the trip starts pay nothing.
- Those who cancel up to 30 days before the trip starts pay a quarter of the price.
- Those who cancel up to 10 days before the trip starts pay half of the price.

## Papers

A visa takes time: travellers with a passport from outside the EU send their papers 9 weeks before the trip starts, all others 2 weeks before it starts.

## Equipment

Rented boots are returned within 4 days after the trip ends. Rented tents are returned within 8 days after the trip ends.
""",
    "building-permit.md": """# Town of Brenton, building office

## Decisions

A decision on a garage is made 5 weeks after the application. If the plot is larger than 1,000 square metres, it takes 3 months after the application.

## Objections

Neighbours can object within one month after the decision.
""",
}
RULES_NEW = [
    ("I borrowed a book for myself on 3 March 2027, I am 45. When do I have to bring it back?", _day(31, "March"), _day(14, "April")),
    ("My son is 8 and borrowed a book on 3 March 2027. When does he have to bring it back?", _day(14, "April"), _day(31, "March")),
    ("I borrowed a film on 3 March 2027. When do I have to bring it back?", _day(10, "March"), _day(31, "March") + "|" + _day(14, "April")),
    ("Until when can I cancel the walking trip without paying anything?", _day(15, "March"), _day(14, "April") + "|" + _day(4, "May")),
    ("Until when can I cancel the walking trip and pay only a quarter of the price?", _day(14, "April"), _day(15, "March") + "|" + _day(4, "May")),
    ("Until when can I cancel the walking trip?", _both(_day(15, "March"), _day(14, "April"), _day(4, "May")), None),
    ("I have a Brazilian passport. By when do I have to send my papers for the walking trip?", _day(12, "March"), _day(30, "April")),
    ("By when do the papers for the walking trip have to be sent?", _both(_day(12, "March"), _day(30, "April")), None),
    ("By when do I have to return the rented tent?", _day(29, "May"), _day(25, "May")),
    ("I applied for a garage on 5 April 2027, my plot has 400 square metres. When is the decision made?", _day(10, "May"), _day(5, "July")),
    ("I applied for a garage on 5 April 2027, my plot has 1,600 square metres. When is the decision made?", _day(5, "July"), _day(10, "May")),
    ("The decision on my neighbour's garage was made on 10 May 2027. Until when can I object?", _day(10, "June"), None),
]


# Written after the marks on counted dates were changed, to see them on answers that nothing was tuned on.
MARKS_NEW_DOCS = {
    "allotment.md": """# Allotment gardens Lindenhof

## Handover

Plot 14 is handed over on 22 March 2027. The water is turned on two weeks after the handover.

## Fees

The first rent is due 21 days after the handover. The deposit is due 5 days before the handover.

## Shed

A shed has to be reported 6 weeks before it is built. The board answers within 20 days after the report.

## Giving up a plot

Whoever gives up a plot has to say so 4 months ahead. In the first year, one month ahead is enough.
""",
    "choir-tour.md": """# Choir tour to Tallinn

## Travel

The choir leaves on 3 June 2027 and comes back on 9 June 2027.

## Payment

The first half of the price is due 12 weeks before departure, the second half 15 days before departure. Costs are refunded 25 days after the return.

## Rehearsals

The last rehearsal takes place 3 days before departure. The concert recording is sent 2 months after the return.

## Leaving out

Singers can drop out free of charge until 7 weeks before departure.
""",
    "washing-machine.md": """# Repair order 5518, washing machine

## Order

The machine was collected on 11 January 2027. The estimate is sent 4 working days after the collection.

## Repair

The repair takes 3 weeks from the collection. Spare parts are guaranteed for 18 months from the collection.

## Storage

Machines that are not picked up are kept for 10 weeks after the collection. The bill is payable within 14 days after it is issued.
""",
}
MARKS_NEW = [
    ("When is the water turned on at plot 14?", _day(5, "April"), None),
    ("By when is the first rent for the plot due?", _day(12, "April"), None),
    ("When does the deposit for the plot have to be paid?", _day(17, "March"), None),
    ("I want to build a shed on 1 July 2027. By when do I have to report it?", _day(20, "May"), None),
    ("I reported my shed on 4 May 2027. By when does the board answer?", _day(24, "May"), None),
    ("I have had my plot for five years and want to give it up on 31 October 2027. When do I have to say so?", _day(30, "June"), _day(30, "September")),
    ("When is the second half of the price for the choir tour due?", _day(19, "May"), None),
    ("By what date does the first half of the tour price have to be paid?", _day(11, "March"), None),
    ("When is the last rehearsal before the tour?", _day(31, "May"), None),
    ("Until when can I drop out of the choir tour free of charge?", _day(15, "April"), None),
    ("When will the recording of the concert be sent?", _day(9, "August"), None),
    ("When are the costs of the tour refunded?", _day(4, "July"), None),
    ("When will the washing machine be repaired?", _day(1, "February"), None),
    ("Until what date are the spare parts guaranteed?", _day(11, "July"), None),
    ("Until when is the washing machine kept if I do not pick it up?", _day(22, "March"), None),
    ("The bill was issued on 2 February 2027. By when do I have to pay it?", _day(16, "February"), None),
]


# Written before the question about the day of an event was tried on them: the rules name events in other words than the dates do.
STARTS_NEW_DOCS = {
    "wedding-hall.md": """# Hall hire, Old Mill

## Booking

The couple marries on 18 September 2027. The contract was signed on 12 January 2027.

## Payment

The down payment is due 10 days after signature. The balance is due 30 days before the wedding.

## Organisation

The number of guests is reported 3 weeks before the celebration. The caterer visits the hall 9 days before the party.

## Afterwards

Lost property is kept for 2 months after the wedding.
""",
    "moving-house.md": """# Move of the Keller family

## Dates

The van comes on 26 April 2027. The old flat is given back to the landlord on 30 April 2027. The new flat can be entered from 19 April 2027.

## To do

Boxes are delivered 12 days before the move. The electricity meter is read 2 days before the flat is returned. The address has to be changed at the town hall within 14 days after the move.

## Post

Letters are forwarded for 6 months after the move.
""",
    "language-exam.md": """# Language certificate, spring round

## Dates

Candidates sit the written test on 8 May 2027. The speaking test takes place on 15 May 2027.

## Rules

Registration ends 5 weeks before the written exam. Withdrawal is free until 20 days before the written exam. The certificate is posted 4 weeks after the oral exam. Complaints are accepted until 10 days after the oral exam.
""",
    "puppy.md": """# Puppy Balu, care sheet

## History

Balu was born on 2 February 2027 and came to our home on 5 April 2027.

## Vaccinations

The first vaccination is given 8 weeks after birth, the second 12 weeks after birth. The vet sees him again 10 days after his arrival.

## Insurance

The insurer has to be told within 3 weeks after the adoption.
""",
}
STARTS_NEW = [
    ("When is the down payment for the hall due?", _day(22, "January"), None),
    ("By when does the balance for the hall have to be paid?", _day(19, "August"), None),
    ("By what date do we have to report the number of guests?", _day(28, "August"), None),
    ("When does the caterer visit the hall?", _day(9, "September"), None),
    ("Until when is lost property kept at the Old Mill?", _day(18, "November"), None),
    ("When are the boxes for the move delivered?", _day(14, "April"), None),
    ("When is the electricity meter read?", _day(28, "April"), None),
    ("By when does the Keller family have to change its address at the town hall?", _day(10, "May"), None),
    ("Until what date are the letters of the Keller family forwarded?", _day(26, "October"), None),
    ("When does registration for the language certificate end?", _day(3, "April"), None),
    ("Until when can I withdraw from the language certificate for free?", _day(18, "April"), None),
    ("When is the language certificate posted?", _day(12, "June"), None),
    ("What is the last day for complaints about the language exam?", _day(25, "May"), None),
    ("When does Balu get the first vaccination?", _day(30, "March"), _day(27, "April")),
    ("When does the vet see Balu again?", _day(15, "April"), None),
    ("By when does the insurer have to be told about Balu?", _day(26, "April"), None),
]


# The last check of the same: written when the rule was finished.
STARTS_LAST_DOCS = {
    "theatre-play.md": """# School play "The Lighthouse"

## Calendar

The curtain rises for the first time on 11 June 2027. The play is shown for the last time on 19 June 2027. Casting was held on 15 February 2027.

## Preparation

Costumes have to be finished 2 weeks before the premiere. Posters are put up 25 days before the premiere. The roles are announced 8 days after the auditions.

## Afterwards

The stage is taken down 3 days after the final performance. Borrowed costumes are returned within 4 weeks after the final performance.
""",
    "heating.md": """# Heating system, 8 Mill Lane

## History

The boiler was put in on 6 September 2027. The chimney sweep came on 20 September 2027.

## Service

The first service is due 11 months after installation. The filter is changed 90 days after installation. The sweep's report arrives 12 days after the inspection.
""",
    "study-trip.md": """# Study trip to Krakow

## Dates

The plane takes off on 4 October 2027 and the group lands at home again on 10 October 2027.

## To do

Online check-in opens 2 days before the outbound flight. Passport copies are handed in 6 weeks before the outbound flight. Reports are due 18 days after the return.
""",
}
STARTS_LAST = [
    ("By when do the costumes for the play have to be finished?", _day(28, "May"), None),
    ("When are the posters for the play put up?", _day(17, "May"), None),
    ("When are the roles announced?", _day(23, "February"), None),
    ("When is the stage taken down?", _day(22, "June"), None),
    ("When is the first service of the boiler due?", _day(6, "August"), None),
    ("When does the heating filter have to be changed?", _day(5, "December"), None),
    ("When does the report of the chimney sweep arrive?", _day(2, "October"), None),
    ("When does online check-in for Krakow open?", _day(2, "October"), None),
    ("By when do we have to hand in the passport copies?", _day(23, "August"), None),
    ("When are the reports on the study trip due?", _day(28, "October"), None),
]


# Prices with a condition next to them, written before the change that looks for them was tried on these. Half of the questions don't meet it.
TERMS_NEW_DOCS = {
    "climbing-hall.md": """# Climbing hall Nordwand, prices

## Entry

A day ticket costs 14 euros for adults and 9 euros for children. Children under 6 climb for free. Groups of eight or more get 20% off the day tickets.

## Hire

Shoes cost 4 euros a day, a harness costs 3 euros a day. From the third day on, shoes cost 2 euros a day.

## Season ticket

The season ticket costs 42 euros a month. No fee is charged in August. Students pay 12 euros a month less.
""",
    "parking-garage.md": """# Parking garage Hafenstrasse, tariff

## Short stay

Each hour costs 3 euros. The first hour is free. After six hours, no more is charged for that day.

## Long stay

A parking space costs 85 euros a month. A second space costs half. Motorbikes pay 30 euros a month.

## Electric cars

Charging costs 50 cents per kilowatt hour. Residents charge for 40 cents.
""",
    "choir-weekend.md": """# Choir weekend in the abbey

## Costs

A single room costs 48 euros a night, a bed in a double room 35 euros a night. Dinner costs 16 euros, singers under 18 pay half for dinner. Breakfast is included.

## Journey

The coach costs 22 euros per person. Whoever travels in their own car pays nothing for the coach and 5 euros for parking.
""",
}
TERMS_NEW = [
    ("What do two adults and a 4-year-old pay for a day ticket in the climbing hall?", r"\b28\b", r"\b37\b"),
    ("What do two adults and a 9-year-old pay for a day ticket in the climbing hall?", r"\b37\b", None),
    ("We are ten adults. What do the day tickets for the climbing hall cost?", r"\b112\b", None),
    ("What does it cost to hire shoes for two days?", r"\b8\b", None),
    ("What does it cost to hire shoes for four days?", r"\b12\b", r"\b16\b"),
    ("What does the season ticket of the climbing hall cost in a whole year?", r"\b462\b", r"\b504\b"),
    ("What does the season ticket cost a student per month?", r"\b30\b", None),
    ("What do shoes and a harness cost for one day?", r"\b7\b", None),
    ("What does it cost to park for four hours?", r"\b9\b", r"\b12\b"),
    ("What do two parking spaces cost per month?", r"127[.,]50?\b", r"\b170\b"),
    ("What does a parking space cost in a whole year?", r"1[,.]?020\b", None),
    ("What does it cost a resident to charge 30 kilowatt hours?", r"\b12\b", r"\b15\b"),
    ("What do a single room for two nights and one dinner cost?", r"\b112\b", None),
    ("My daughter is 15 and sings in the choir. What do a bed in a double room for one night and dinner cost for her?", r"\b43\b", r"\b51\b"),
]


# Prices that change from some day on, written before the code that divides the days was tried on any but the shoes of TERMS_NEW and the skis of CONDITIONS
PARTS_NEW_DOCS = {
    "boat-hire.md": """# Boat hire at the lake

## Prices

A rowing boat costs 32 euros a day, from the fourth day on 20 euros a day. A paddle board costs 18 euros a day. From the third day on, a paddle board costs 11 euros a day.

Life jackets cost 2 euros a day. Hire is paid in advance.
""",
    "storage.md": """# Furniture store Lager Nord

## Rent

A small room costs 60 euros a month. From the seventh month on, a small room costs 45 euros a month. A large room costs 110 euros a month.

## Transport

The van costs 25 euros an hour. From the fifth hour on, the van is free.
""",
    "guesthouse.md": """# Guesthouse Seeblick

## Rooms

A double room costs 90 euros a night. From the sixth night on, the double room costs 70 euros a night. Breakfast costs 11 euros per person. Parking costs 6 euros a night.
""",
}
PARTS_NEW = [
    ("What does a paddle board cost for six days?", r"\b80\b", None),
    ("What does a paddle board cost for two days?", r"\b36\b", r"\b47\b"),
    ("What does a rowing boat cost for five days?", r"\b136\b", None),
    ("What do life jackets cost for five days?", r"\b10\b", None),
    ("What does a small room cost for ten months?", r"\b540\b", None),
    ("What does a large room cost for eight months?", r"\b880\b", None),
    ("What does the van cost for seven hours?", r"\b100\b", None),
    ("What does a double room cost for eight nights?", r"\b660\b", None),
    ("What does a double room cost for three nights?", r"\b270\b", None),
    ("What does a double room with parking cost for seven nights?", r"\b632\b", None),
]


# Written when the code for PARTS_NEW was finished, and run once
PARTS_LAST_DOCS = {
    "tool-hire.md": """# Tool hire Bauhof Sued

## Prices

A concrete mixer costs 28 euros a day. From the fifth day on, a concrete mixer costs 19 euros a day. A floor sander costs 34 euros a day, from the third day on 24 euros a day.

A ladder costs 8 euros a day. Delivery costs 15 euros.
""",
    "language-school.md": """# Language school Babel

## Private lessons

A private lesson costs 42 euros. From the eleventh lesson on, a private lesson costs 36 euros. A conversation evening costs 9 euros.

## Coursebook

The coursebook costs 27 euros.
""",
    "kennel.md": """# Dog kennel Pfotenhof

## Boarding

A large dog costs 31 euros a night. From the eighth night on, a large dog costs 26 euros a night. A small dog costs 22 euros a night.

Food is included. A walk costs 7 euros.
""",
}
PARTS_LAST = [
    ("What does a concrete mixer cost for seven days?", r"\b169\b", None),
    ("What does a concrete mixer cost for three days?", r"\b84\b", None),
    ("What does a floor sander cost for four days?", r"\b116\b", None),
    ("What does a ladder cost for six days?", r"\b48\b", None),
    ("What do a concrete mixer for six days and the delivery cost?", r"\b165\b", None),
    ("What do 15 private lessons cost?", r"\b600\b", None),
    ("What do eight private lessons and the coursebook cost?", r"\b363\b", None),
    ("What does it cost to board a large dog for ten nights?", r"\b295\b", None),
    ("What does it cost to board a small dog for ten nights?", r"\b220\b", None),
    ("What does it cost to board a large dog for five nights?", r"\b155\b", None),
]


# The last set for conditions of a price, written when the code was finished, and run once
TERMS_LAST_DOCS = {
    "ice-rink.md": """# Ice rink Polaris

## Admission

Adults pay 8 euros, children pay 5 euros. Children under 4 skate for free. Groups of twelve or more get 25% off the admission.

## Skates

Skates cost 6 euros a day. From the third day on, skates cost 4 euros a day. Sharpening costs 9 euros.

## Lockers

A locker costs 13 euros a month. No rent is charged in June and July.
""",
    "car-sharing.md": """# Car sharing Rollwerk

## Tariff

A small car costs 39 euros a day. From the fourth day on, a small car costs 29 euros a day. A van costs 68 euros a day.

Cleaning costs 17 euros. Members get 5 euros off the cleaning.

## Child seats

A child seat costs 4 euros a day and is free for children under 2.
""",
    "swimming-course.md": """# Swimming courses

## Fees

A course costs 74 euros a month. The second child of a family pays half. Lessons are not held in December, and no fee is charged in December.

## Equipment

Goggles cost 12 euros, a cap costs 3 euros.
""",
}
TERMS_LAST = [
    ("What do two adults and a 3-year-old pay at the ice rink?", r"\b16\b", r"\b21\b"),
    ("What do two adults and a 6-year-old pay at the ice rink?", r"\b21\b", None),
    ("We are 14 adults. What does admission to the ice rink cost?", r"\b84\b", None),
    ("What does it cost to hire skates for two days?", r"\b12\b", None),
    ("What does it cost to hire skates for five days?", r"\b24\b", None),
    ("What does a locker at the ice rink cost in a whole year?", r"\b130\b", None),
    ("What does a small car cost for two days?", r"\b78\b", None),
    ("What does a small car cost for six days?", r"\b204\b", None),
    ("What does a van cost for five days?", r"\b340\b", None),
    ("What do a small car for five days and cleaning cost?", r"\b192\b", None),
    ("What does the cleaning of the car cost for a member?", r"\b12\b", None),
    ("What does a swimming course cost in a whole year?", r"\b814\b", None),
    ("What do two children of a family pay for the swimming course per month?", r"\b111\b", None),
    ("What do goggles and a cap cost for two children?", r"\b30\b", None),
]


# Amounts with a condition that is easy to argue about ("3 is over 4"), written before the change they are meant to judge
ARGUED_NEW_DOCS = {
    "aquarium.md": """# Aquarium Meerblick

## Tickets

Adults pay 19 euros, children pay 11 euros. Children under 5 visit for free. People over 65 pay 15 euros.

## Guided tour

The guided tour costs 6 euros per person on top of the ticket. Members of the friends' association pay nothing for the tour.

## Parking

Parking costs 2 euros an hour, at most 9 euros a day.
""",
    "pottery.md": """# Pottery workshop Tonwerk

## Courses

An evening course costs 145 euros. Students get 20 euros off the course. Clay costs 12 euros per bag, and the first bag is included.

## Firing

Firing costs 4 euros per piece. Pieces under 10 centimetres are fired for half the price.

## Open studio

The open studio costs 9 euros an hour. From the third hour on, it costs 6 euros an hour.
""",
    "ferry.md": """# Island ferry

## Fares

A single crossing costs 13 euros for adults and 7 euros for children. Children under 6 travel for free. A return ticket costs 22 euros for adults and 12 euros for children.

## Bicycles and dogs

A bicycle costs 5 euros per crossing. Dogs travel for 3 euros per crossing, guide dogs for free.

## Groups

Groups of fifteen or more get 20% off the fares.
""",
}
ARGUED_NEW = [
    ("What do two adults and a 4-year-old pay for tickets to the aquarium?", r"\b38\b", r"\b49\b"),
    ("What do two adults and a 5-year-old pay for tickets to the aquarium?", r"\b49\b", None),
    ("What do one adult and a 70-year-old pay for tickets to the aquarium?", r"\b34\b", r"\b38\b"),
    ("What do three adults pay for the aquarium with the guided tour?", r"\b75\b", None),
    ("What does parking at the aquarium cost for seven hours?", r"\b9\b", None),
    ("What does parking at the aquarium cost for three hours?", r"\b6\b", None),
    ("What does the evening course at the pottery cost for a student with three bags of clay?", r"\b149\b", None),
    ("What does the evening course at the pottery cost with two bags of clay?", r"\b157\b", None),
    ("What does firing six pieces of 8 centimetres cost?", r"\b12\b", None),
    ("What does firing five pieces of 20 centimetres cost?", r"\b20\b", None),
    ("What do two adults, a 9-year-old and a 2-year-old pay for a single crossing?", r"\b33\b", None),
    ("What does a return ticket cost for two adults and an 8-year-old?", r"\b56\b", None),
    ("What does a single crossing cost for one adult with a guide dog?", r"\b13\b", r"\b16\b"),
    ("What does a single crossing cost for 20 adults?", r"\b208\b", None),
]
ARGUED_LAST_DOCS = {
    "trampoline.md": """# Trampoline hall Springwerk

## Entry

One hour costs 12 euros for adults and 8 euros for children. Children under 7 jump for 5 euros an hour. Jumping socks cost 3 euros a pair.

## Birthday parties

A party costs 160 euros for up to ten children. Every further child costs 14 euros. The birthday child pays nothing.
""",
    "choir-trip.md": """# Choir trip to Lindau

## Costs

The bus costs 48 euros per person. A bed in a shared room costs 34 euros a night, a single room 59 euros a night. Members under 18 pay half for the bus.

## Meals

Breakfast is included. Dinner costs 16 euros. On the first evening, dinner is paid by the choir.
""",
    "tool-library.md": """# Tool library

## Fees

The yearly fee is 36 euros. Households with children pay 28 euros. New members pay nothing in the first year.

## Late returns

A late return costs 2 euros a day. The first two days are not charged. The fee is at most 20 euros.

## Delivery

Delivery costs 7 euros and is free for people over 70.
""",
}
ARGUED_LAST = [
    ("What do two adults and a 6-year-old pay for one hour in the trampoline hall?", r"\b29\b", r"\b32\b"),
    ("What do two adults and a 7-year-old pay for one hour in the trampoline hall?", r"\b32\b", r"\b29\b"),
    ("What does one hour in the trampoline hall cost for an adult who needs jumping socks?", r"\b15\b", None),
    ("What do two hours in the trampoline hall cost for a 5-year-old?", r"\b10\b", r"\b16\b"),
    ("What does a birthday party for eight children cost in the trampoline hall?", r"\b160\b", None),
    ("What does a birthday party for thirteen children cost in the trampoline hall?", r"\b202\b|\b188\b", None),
    ("What does the bus to Lindau cost for a member who is 16?", r"\b24\b", None),
    ("What does the bus to Lindau cost for a member who is 19?", r"\b48\b", r"\b24\b"),
    ("What do the bus and two nights in a shared room cost for an adult member?", r"\b116\b", None),
    ("What do three nights in a single room cost on the choir trip?", r"\b177\b", None),
    ("What does a late return cost after six days at the tool library?", r"\b8\b", None),
    ("What does a late return cost after 30 days at the tool library?", r"\b20\b", None),
    ("What do the yearly fee and a delivery cost for a household with children?", r"\b35\b", r"\b43\b"),
    ("What do the yearly fee and a delivery cost for a 75-year-old without children who has been a member for years?", r"\b36\b", r"\b43\b"),
]


# The third set, written when the code was finished, and run once
ARGUED_FINAL_DOCS = {
    "castle.md": """# Castle Hohenfels

## Admission

Adults pay 14 euros and children pay 8 euros. Children under 6 get in for free. Visitors over 65 pay 10 euros.

## Audio guide

An audio guide costs 4 euros. For children under 12 it costs 2 euros.
""",
    "riding.md": """# Riding stable Birkenhof

## Lessons

A group lesson costs 26 euros, a private lesson costs 44 euros. Riders under 16 pay 19 euros for a group lesson.

## Holiday week

The holiday week costs 290 euros. Children under 10 pay 240 euros. Lunch is included.

## Boarding a horse

Boarding costs 310 euros a month. No fee is charged in August.
""",
    "cinema.md": """# Cinema Lichtburg

## Tickets

A ticket costs 11 euros. Children between 4 and 12 pay 7 euros. People over 60 pay 9 euros on weekdays.

## Snacks

A large popcorn costs 6 euros, a drink costs 4 euros.
""",
}
ARGUED_FINAL = [
    ("What do two adults and a 5-year-old pay for admission to the castle?", r"\b28\b", r"\b36\b"),
    ("What do two adults and a 6-year-old pay for admission to the castle?", r"\b36\b", None),
    ("What do one adult and my 68-year-old mother pay for admission to the castle?", r"\b24\b", None),
    ("What do admission and an audio guide cost for a 9-year-old at the castle?", r"\b10\b", None),
    ("What do three group lessons cost for a 14-year-old rider?", r"\b57\b", None),
    ("What do three group lessons cost for a 20-year-old rider?", r"\b78\b", None),
    ("What does the holiday week cost for an 8-year-old and a 12-year-old?", r"\b530\b", None),
    ("What does it cost to board a horse for a whole year?", r"3[,.]?410\b", None),
    ("What do one adult and an 8-year-old pay for cinema tickets?", r"\b18\b", None),
    ("What do two adults and a 13-year-old pay for cinema tickets?", r"\b33\b", None),
]


def main(split, out, mode="detailed", only=""):
    docs, cases = {"look": (LOOK_DOCS, LOOK), "held": (HELD_DOCS, HELD), "sums": (SUMS_DOCS, SUMS), "sums-held": (SUMS_HELD_DOCS, SUMS_HELD), "sums-new": (SUMS_NEW_DOCS, SUMS_NEW), "absent": (SUMS_NEW_DOCS, ABSENT),
          "conditions": (CONDITIONS_DOCS, CONDITIONS), "conditions-held": (CONDITIONS_HELD_DOCS, CONDITIONS_HELD),
          "distract-held": (DISTRACT_HELD_DOCS, DISTRACT_HELD), "steps-held": (STEPS_HELD_DOCS, STEPS_HELD),
          "terms-held": (TERMS_HELD_DOCS, TERMS_HELD), "dates": (DATES_DOCS, DATES), "dates-held": (DATES_HELD_DOCS, DATES_HELD),
          "dates-new": (DATES_NEW_DOCS, DATES_NEW), "dates-last": (DATES_LAST_DOCS, DATES_LAST),
          "rules": (RULES_DOCS, RULES), "rules-held": (RULES_HELD_DOCS, RULES_HELD),
          "rules-new": (RULES_NEW_DOCS, RULES_NEW),
          "marks-new": (MARKS_NEW_DOCS, MARKS_NEW),
          "starts-new": (STARTS_NEW_DOCS, STARTS_NEW), "starts-last": (STARTS_LAST_DOCS, STARTS_LAST), "terms-new": (TERMS_NEW_DOCS, TERMS_NEW),
          "parts-new": (PARTS_NEW_DOCS, PARTS_NEW), "parts-last": (PARTS_LAST_DOCS, PARTS_LAST),
          "terms-last": (TERMS_LAST_DOCS, TERMS_LAST),
          "argued-new": (ARGUED_NEW_DOCS, ARGUED_NEW), "argued-last": (ARGUED_LAST_DOCS, ARGUED_LAST),
          "argued-final": (ARGUED_FINAL_DOCS, ARGUED_FINAL)}[split]
    folder = Path(tempfile.mkdtemp())
    (folder / "docs").mkdir()
    for name, text in docs.items():
        (folder / "docs" / name).write_text(text, encoding="utf-8")
    p = RAGPipeline(dataclasses.replace(Settings(), docs_dir=folder / "docs", db_dir=folder / "db", seed=1, answer_cache=False))
    p.ingest()
    done: list[dict] = []
    with open(out, "w", encoding="utf-8", newline="\n") as log:
        for question, right, wrong in cases:
            if only not in question:
                continue
            start = time.time()
            turn = [e.turn for e in answer_events(p, question, [], Options(mode=mode)) if e.turn][-1]
            answer = turn.answer.replace("\n", " ")
            ok = bool(re.search(right, answer, re.I)) and not (wrong and re.search(wrong, answer, re.I))
            marks = [c.status + (" (loose)" if c.loose else "") for c in turn.checks] + ["no source"] * len(turn.unsourced)
            done.append({"set": split, "mode": mode, "right": ok, "question": question, "answer": turn.answer, "marks": marks, "s": round(time.time() - start)})
            log.write(json.dumps(done[-1], ensure_ascii=False) + "\n")
            log.flush()
            print("ok  " if ok else "MISS", f"{done[-1]['s']}s | {question} | {answer} | {marks}", flush=True)
    print(f"{split}: {sum(d['right'] for d in done)}/{len(done)} right")


if __name__ == "__main__":
    main(*sys.argv[1:])
