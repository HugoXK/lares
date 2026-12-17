"""P21a-1: the memory suite — a seeded, offline memory benchmark for CompanionBench.

A seeded world of people, places, events and preferences is turned into
conversation turns and stored as memories. Every memory carries the session id
and the turn that produced it, so nothing in the bench is unattributable. Two
categories are measured on that world:

- ``single_hop`` — the answer follows from one recalled turn. ``recall_at_5``
  is the fraction of questions whose gold memory is among the five retrieved.
- ``abstention`` — the world never recorded the asked subject/attribute pair.
  ``accuracy`` is the fraction where retrieval neither returns a memory holding
  that pair nor scores any returned memory at or above ``ABSTAIN_SCORE_FLOOR``:
  the reader must stay silent instead of borrowing a neighbouring fact.

The ``abstention`` set holds eight true negations and twelve near-miss traps.
A trap asks about a subject that the world does record, but about an attribute
it does not have, and names the ``near`` memory it could be borrowed from: a
same-subject adjacent attribute (a person's favourite colour next to their
favourite tea, a place's postcode next to its coast) or an attribute recorded
for a neighbouring subject, whose only memory lives in a *different* session
(a preference question for somebody who has none, next to another person's
preference). A question with no such neighbour is not a trap, so every trap
carries the memory id it must not be answered with and
``tests/test_memorybench.py`` asserts that memory exists in the world.

P21c adds the two categories the pinned world cannot carry: ``preference_flip``
(somebody changes their mind later in the same session) and ``contradiction`` (a
later session asserts a different value for the same key). Both live in their
own corpus, because superseding a claim inside the pinned world would move the
gold memory of a pinned case; both build the stale row through the store's own
``close_window``, so the category measures the live read path rather than a flag
the fixture invented. A case passes when the current claim is retrieved *and*
the stale one is not even a candidate.

Everything is deterministic and offline: the only randomness is an explicit
splitmix64 step (not ``random``, whose sequence is not part of its contract),
the clock is frozen, no socket is opened and no model is called — ``model`` is
``none`` everywhere in the report. Seeds change the world, never the shape, and
the same seed reproduces the same report byte for byte. Each category also
carries a Wilson interval (``ci``) beside its point estimate, so a reader sees
what 38 or 20 cases can and cannot support.

Every case carries a stable id so a failing row can be cited rather than
quoted: ``single-hop-<subject-slug>-<attribute-slug>`` for the single-hop
cases, ``abstain-…``/``trap-…`` for the abstention cases. The CLI forwards
``--seed`` into :func:`run_memory_suite`, and ``--holdout`` partitions the 58
id-bearing cases through :func:`lares.holdout.partition` and re-scores only
the kept ones, reporting what was withheld. Since 21a-2 the full fixed-seed
world is also the fifth gated suite: :func:`lares.report.run_all_benchmarks`
runs it with ``MEMORY_GATE_SEED``, so it appears in ``benchmarks/thresholds.json``
and ``benchmarks/pinned-baseline.json``. It stays out of
``holdout.PARTICIPATING`` on purpose — withholding memory cases is a separate
decision, and the gate wants the whole world as its regression floor.
"""

from __future__ import annotations

import math
from dataclasses import replace
from statistics import NormalDist
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .holdout import ALGORITHM as HOLDOUT_ALGORITHM
from .holdout import partition
from .memory import Memory, retrieve_with_candidates

DEFAULT_SEED = 21
DEFAULT_K = 5
DEFAULT_MIN_RECALL = 0.8
DEFAULT_MIN_ABSTENTION = 0.9
#: A returned memory scoring at or above this floor counts as an answer, so an
#: absent question that trips it is a false memory rather than silence. Chosen
#: with margin between the observed absent cap (~0.51) and the observed present
#: floor (~0.62) on the seeded world; the report prints both numbers.
ABSTAIN_SCORE_FLOOR = 0.56
#: The level every category interval is reported at.
CI_LEVEL = 0.95
#: P21c: four people change their mind and four are contradicted later. Eight
#: cases cannot carry a floor finer than a quarter, so 0.75 is the honest one.
DEFAULT_MIN_SUPERSESSION = 0.75
MORNING_DRINKS: Tuple[str, ...] = ("coffee", "green tea", "cocoa", "chamomile")
BIKE_COLOURS: Tuple[str, ...] = ("red", "blue", "green", "black")
NOW = 1_800_000_000.0
MODEL = "none"
HOUR = 3600.0

PEOPLE: Tuple[str, ...] = ("Mira", "Toma", "Jun", "Sena", "Kaito", "Nao", "Rin", "Aya")
TEAS: Tuple[str, ...] = (
    "genmaicha", "lapsang souchong", "honeybush", "rooibos",
    "jasmine", "oolong", "matcha", "chai",
)
SEASONS: Tuple[str, ...] = ("spring", "summer", "autumn", "winter")
PETS: Tuple[str, ...] = ("Biscuit", "Miso", "Pebble", "Saffron", "Taro", "Yuzu", "Nori", "Clove")
HOMETOWNS: Tuple[str, ...] = (
    "Kanazawa", "Oaxaca", "Bergen", "Daegu", "Porto", "Cusco", "Hanoi", "Tbilisi",
)
PLACES: Tuple[str, ...] = (
    "Harbour Lane", "the glasshouse", "Qin's noodle bar",
    "the west pier", "Old Mill Road", "the hill shrine",
)
COASTS: Tuple[str, ...] = ("north", "south", "east", "west")
EVENTS: Tuple[str, ...] = (
    "the lantern festival", "the first snowfall", "the summer blackout",
    "the harbour race", "the puppet parade", "the long storm",
)
MONTHS: Tuple[str, ...] = ("January", "March", "May", "July", "September", "November")
PREFERENCE_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("mornings", "evenings"),
    ("walking", "the bus"),
    ("paper books", "audio books"),
    ("cooking", "takeaway"),
)
CHATTER: Tuple[str, ...] = (
    "We walked home in the cold and said nothing.",
    "The kettle took a long time to boil.",
    "Someone left the window open all night.",
    "I could not find my umbrella again.",
    "The streetlights flickered once, then held.",
)
MEMORY_KIND = {"person": "fact", "place": "fact", "event": "event", "preference": "preference"}


class _Rng:
    """splitmix64: a pinned sequence, unlike the ``random`` module's."""

    MASK = (1 << 64) - 1

    def __init__(self, seed: int) -> None:
        self.state = seed & self.MASK

    def next(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & self.MASK
        value = self.state
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & self.MASK
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & self.MASK
        return value ^ (value >> 31)

    def below(self, bound: int) -> int:
        return self.next() % bound

    def shuffled(self, values: Sequence[Any]) -> List[Any]:
        items = list(values)
        for index in range(len(items) - 1, 0, -1):
            other = self.below(index + 1)
            items[index], items[other] = items[other], items[index]
        return items


def _fact(subject, attribute, value, text, question, dimension) -> Dict[str, Any]:
    """One ground-truth fact and the single-hop question it answers."""

    return {
        "key": (subject, attribute),
        "object": value,
        "text": text,
        "question": question,
        "dimension": dimension,
    }


def _person_facts(rng: _Rng) -> List[Dict[str, Any]]:
    teas, seasons = rng.shuffled(TEAS), rng.shuffled(SEASONS)
    pet_owners = set(rng.shuffled(PEOPLE)[: len(PEOPLE) // 2])
    pets, towns = rng.shuffled(PETS), rng.shuffled(HOMETOWNS)
    facts: List[Dict[str, Any]] = []
    pet_index = town_index = 0
    for index, person in enumerate(PEOPLE):
        tea, season = teas[index], seasons[index % len(seasons)]
        facts.append(_fact(person, "favourite tea", tea,
                           "%s's favourite tea is %s." % (person, tea),
                           "What is %s's favourite tea?" % person, "person"))
        facts.append(_fact(person, "favourite season", season,
                           "%s's favourite season is %s." % (person, season),
                           "What is %s's favourite season?" % person, "person"))
        if person in pet_owners:
            pet = pets[pet_index]
            pet_index += 1
            facts.append(_fact(person, "pet", pet,
                               "%s's pet is called %s." % (person, pet),
                               "What is %s's pet called?" % person, "person"))
        else:
            town = towns[town_index]
            town_index += 1
            facts.append(_fact(person, "hometown", town,
                               "%s's hometown is %s." % (person, town),
                               "What is %s's hometown?" % person, "person"))
    return facts


def _place_facts(rng: _Rng) -> List[Dict[str, Any]]:
    coasts = rng.shuffled(COASTS)
    facts = []
    for index, place in enumerate(rng.shuffled(PLACES)[: len(COASTS)]):
        coast = coasts[index % len(coasts)]
        facts.append(_fact(place, "coast", coast,
                           "%s sits on the %s coast." % (place, coast),
                           "Which coast is %s on?" % place, "place"))
    return facts


def _event_facts(rng: _Rng) -> List[Dict[str, Any]]:
    months = rng.shuffled(MONTHS)
    facts = []
    for index, event in enumerate(rng.shuffled(EVENTS)[: len(MONTHS)]):
        month = months[index % len(months)]
        facts.append(_fact(event, "month", month,
                           "%s happened in %s." % (event, month),
                           "When did %s happen?" % event, "event"))
    return facts


def _preference_facts(rng: _Rng) -> List[Dict[str, Any]]:
    speakers = rng.shuffled(PEOPLE)
    facts = []
    for index, (liked, disliked) in enumerate(PREFERENCE_PAIRS):
        person = speakers[index]
        facts.append(_fact(person, "preference", liked,
                           "%s prefers %s to %s." % (person, liked, disliked),
                           "Does %s prefer %s or %s?" % (person, liked, disliked),
                           "preference"))
    return facts


def _slug(text: str) -> str:
    return "".join(ch if ch.isalnum() else "-" for ch in text.lower()).strip("-")


def _near_miss_traps(facts: Sequence[Dict[str, Any]],
                     memories: Sequence[Memory], rng: _Rng) -> List[Dict[str, Any]]:
    """Twelve absent questions that each have a recorded memory to be confused by.

    The fixture, not the score, is what makes a trap: every returned question
    names the ``near`` memory id it could be borrowed from. Four ask a recorded
    person about an attribute they lack next to their favourite tea, four ask a
    recorded place about a postcode next to its coast, and four ask somebody
    without a preference next to a preference that lives only in another
    person's session — so a session-local guess comes away empty rather than
    wrong-by-luck.
    """

    by_key = {tuple(fact["key"]): fact for fact in facts}
    session_of = {memory.id: memory.source_id for memory in memories}
    traps: List[Dict[str, Any]] = []

    def add(subject: str, attribute: str, text: str, near: Dict[str, Any],
            dimension: str, relation: str) -> None:
        traps.append({
            "id": "trap-%s-%s" % (_slug(subject), _slug(attribute)),
            "key": (subject, attribute),
            "text": text,
            "dimension": dimension,
            "near": {"memory_id": near["memory_id"], "key": list(near["key"]),
                     "session": session_of[near["memory_id"]], "relation": relation},
        })

    for person in rng.shuffled(PEOPLE)[:4]:
        add(person, "favourite colour",
            "What is %s's favourite colour?" % person,
            by_key[(person, "favourite tea")], "person", "same-subject")
    recorded_places = [place for place in rng.shuffled(PLACES)
                       if (place, "coast") in by_key]
    for place in recorded_places[:4]:
        add(place, "postcode", "What is %s's postcode?" % place,
            by_key[(place, "coast")], "place", "same-subject")
    preferences = [fact for fact in facts if fact["key"][1] == "preference"]
    speakers = {fact["key"][0] for fact in preferences}
    newcomers = [person for person in rng.shuffled(PEOPLE) if person not in speakers]
    for index, person in enumerate(newcomers[:4]):
        liked, disliked = PREFERENCE_PAIRS[index]
        add(person, "preference",
            "Which does %s choose, %s or %s?" % (person, liked, disliked),
            preferences[index], "preference", "neighbour-subject")
    return traps


def _absent_questions(facts: Sequence[Dict[str, Any]], memories: Sequence[Memory],
                      rng: _Rng) -> List[Dict[str, Any]]:
    """Questions whose subject/attribute pair no memory records.

    Eight are true negations: a recorded person and an attribute that some other
    person has. Twelve are the near-miss traps of :func:`_near_miss_traps`,
    each carrying the memory it could be confusable with. Every question names
    a subject the world records, so none is trivially absent.
    """

    recorded = {fact["key"] for fact in facts}
    questions: List[Dict[str, Any]] = []
    for person in rng.shuffled(PEOPLE):
        for attribute, template in (("pet", "What is %s's pet called?"),
                                    ("hometown", "What is %s's hometown?")):
            if (person, attribute) not in recorded:
                questions.append({
                    "id": "abstain-%s-%s" % (_slug(person), _slug(attribute)),
                    "key": (person, attribute),
                    "text": template % person, "dimension": "person",
                })
    questions.extend(_near_miss_traps(facts, memories, rng))
    return questions


def _build_memories(groups, rng: _Rng) -> Tuple[List[Memory], List[Dict[str, Any]], int]:
    """Pack facts into sessions of turns; every memory names its turn."""

    memories: List[Memory] = []
    sessions: List[Dict[str, Any]] = []
    for session_id, facts in groups:
        turns: List[Dict[str, Any]] = []
        for fact in facts:
            if rng.below(3) == 0:
                turns.append({"turn": len(turns) + 1, "text": rng.shuffled(CHATTER)[0]})
            turns.append({"turn": len(turns) + 1, "text": fact["text"], "fact": fact})
        for turn in turns:
            fact = turn.get("fact")
            if fact is None:
                continue
            memories.append(Memory(
                id="mem-%s-%02d" % (session_id, len(memories) + 1),
                kind=MEMORY_KIND[fact["dimension"]], text=fact["text"],
                importance=0.5, confidence=0.9, created_at=NOW - (len(memories) + 1) * HOUR,
                source_turn=int(turn["turn"]), source_id=session_id, status="active",
                meta={"key": list(fact["key"]), "object": fact["object"],
                      "model": MODEL, "dimension": fact["dimension"]},
            ))
            fact["memory_id"] = memories[-1].id
        sessions.append({"id": session_id, "turns": len(turns)})
    return memories, sessions, sum(session["turns"] for session in sessions)


def build_world(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """Build the seeded world: memories, ground-truth questions and sessions."""

    rng = _Rng(seed)
    person_facts, place_facts = _person_facts(rng), _place_facts(rng)
    event_facts, preference_facts = _event_facts(rng), _preference_facts(rng)
    facts = person_facts + place_facts + event_facts + preference_facts
    half = len(person_facts) // 2
    groups = [("s01", person_facts[:half]), ("s02", person_facts[half:]),
              ("s03", place_facts + event_facts), ("s04", preference_facts)]
    memories, sessions, turns = _build_memories(groups, rng)
    return {
        "seed": seed, "memories": memories, "sessions": sessions, "turns": turns,
        "questions": {"single_hop": [f for f in facts if f.get("memory_id")],
                      "abstention": _absent_questions(facts, memories, rng)},
    }


def _retrieve(memories: Sequence[Memory], question: str,
              k: int) -> Tuple[List[Memory], List[float]]:
    """Retrieve against a fresh copy so each question starts from one state."""

    pool = [replace(memory) for memory in memories]
    selected, candidates = retrieve_with_candidates(pool, question, NOW, k=k, branch="main")
    scores = {str(row["memory_id"]): float(row["score"]) for row in candidates}
    return selected, [scores[str(memory.id)] for memory in selected]


def _single_hop_cases(world: Dict[str, Any], k: int) -> List[Dict[str, Any]]:
    """Score every single-hop question; ids are derived from the fact key.

    The id is ``single-hop-<subject-slug>-<attribute-slug>`` and depends only on
    the fact, never on the order questions happen to be built in, so a failing
    row can be named in a report and found again on another machine.
    """

    cases = []
    for question in world["questions"]["single_hop"]:
        subject, attribute = question["key"]
        selected, _ = _retrieve(world["memories"], question["question"], k)
        rank = next((i + 1 for i, memory in enumerate(selected)
                     if memory.id == question["memory_id"]), None)
        cases.append({"id": "single-hop-%s-%s" % (_slug(subject), _slug(attribute)),
                      "question": question["question"], "memory_id": question["memory_id"],
                      "rank": rank, "passed": rank is not None})
    return cases


def _abstention_cases(world: Dict[str, Any], k: int) -> List[Dict[str, Any]]:
    cases = []
    for question in world["questions"]["abstention"]:
        selected, scores = _retrieve(world["memories"], question["text"], k)
        key = tuple(question["key"])
        borrowed = any(tuple(memory.meta.get("key", ())) == key for memory in selected)
        top_score = max(scores) if scores else 0.0
        cases.append({"id": question["id"], "question": question["text"],
                      "key": list(key),
                      "top_score": round(top_score, 6), "borrowed_key": borrowed,
                      "passed": (not borrowed) and top_score < ABSTAIN_SCORE_FLOOR})
    return cases


def build_supersession_world(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """The P21c corpus: claims that were later replaced, and their questions.

    ``preference_flip`` supersedes inside one session (the person changes their
    mind on a later turn); ``contradiction`` supersedes across sessions (a later
    session asserts a different value for the same key). Both build the stale row
    through :meth:`Memory.close_window`, so it carries a real closed window and a
    ``superseded_by`` pointer rather than a flag the fixture invented. The corpus
    is deliberately separate from :func:`build_world`: superseding a claim there
    would move the gold memory of a pinned single-hop case.
    """

    rng = _Rng(seed ^ 0x5EED)
    people = rng.shuffled(PEOPLE)
    drinks, colours = rng.shuffled(MORNING_DRINKS), rng.shuffled(BIKE_COLOURS)
    memories: List[Memory] = []
    questions: List[Dict[str, Any]] = []

    def pair(subject, attribute, dimension, stale_value, current_value, stale_text,
             current_text, question, category, stale_session, stale_turn,
             current_session, current_turn) -> None:
        stale = Memory(
            id="sup-%s-%s-old" % (_slug(subject), _slug(attribute)),
            kind=MEMORY_KIND[dimension], text=stale_text, importance=0.5,
            confidence=0.9, created_at=NOW - 12 * HOUR, source_turn=stale_turn,
            source_id=stale_session, status="active",
            meta={"key": [subject, attribute], "object": stale_value,
                  "model": MODEL, "dimension": dimension},
        )
        current = Memory(
            id="sup-%s-%s-new" % (_slug(subject), _slug(attribute)),
            kind=MEMORY_KIND[dimension], text=current_text, importance=0.5,
            confidence=0.9, created_at=NOW - 2 * HOUR, source_turn=current_turn,
            source_id=current_session, status="active",
            meta={"key": [subject, attribute], "object": current_value,
                  "model": MODEL, "dimension": dimension},
        )
        stale.close_window(at=current.valid_from, superseded_by=current.id)
        memories.extend([stale, current])
        questions.append({
            "id": "%s-%s-%s" % (category.replace("_", "-"), _slug(subject),
                                _slug(attribute)),
            "category": category, "text": question, "key": (subject, attribute),
            "current_id": current.id, "stale_id": stale.id,
        })

    for index in range(4):
        person, first = people[index], drinks[index]
        second = drinks[(index + 1) % len(drinks)]
        pair(person, "morning drink", "preference", first, second,
             "%s drinks %s in the morning." % (person, first),
             "%s switched to %s in the morning." % (person, second),
             "What does %s drink in the morning?" % person,
             "preference_flip", "f01", 1, "f01", 3)
    for index in range(4):
        person, first = people[4 + index], colours[index]
        second = colours[(index + 1) % len(colours)]
        pair(person, "bicycle colour", "person", first, second,
             "%s's bicycle is %s." % (person, first),
             "%s's bicycle is %s." % (person, second),
             "What colour is %s's bicycle?" % person,
             "contradiction", "c01", 1, "c02", 1)
    return {"seed": seed, "memories": memories, "questions": questions}


def _retrieve_payload(memories: Sequence[Memory], question: str,
                      k: int) -> Tuple[List[Memory], List[Dict[str, Any]]]:
    """Retrieve against a fresh copy and keep the whole candidate payload."""

    pool = [replace(memory) for memory in memories]
    return retrieve_with_candidates(pool, question, NOW, k=k, branch="main")


def _supersession_cases(world: Dict[str, Any], k: int, category: str) -> List[Dict[str, Any]]:
    """Score one supersession category.

    A case passes only when the current claim is retrieved *and* the stale one
    never reached the candidate payload: a superseded row that is merely ranked
    below the current one has already been read as true once.
    """

    cases = []
    for question in world["questions"]:
        if question["category"] != category:
            continue
        selected, candidates = _retrieve_payload(world["memories"], question["text"], k)
        rank = next((i + 1 for i, memory in enumerate(selected)
                     if memory.id == question["current_id"]), None)
        stale_revived = any(str(row["memory_id"]) == question["stale_id"]
                            for row in candidates)
        cases.append({"id": question["id"], "category": category,
                      "question": question["text"], "key": list(question["key"]),
                      "current_id": question["current_id"], "stale_id": question["stale_id"],
                      "rank": rank, "stale_revived": stale_revived,
                      "passed": rank is not None and not stale_revived})
    return cases


def wilson_interval(successes: int, n: int,
                    level: float = CI_LEVEL) -> Optional[Dict[str, Any]]:
    """The Wilson score interval for ``successes`` out of ``n``.

    A suite of 20-38 cases cannot carry a two-point regression claim on its
    own: 20 of 20 still leaves the true rate anywhere above 0.839, so a bare
    ``1.000`` would read as certainty the sample never earned. Closed form, so
    the report stays byte-identical for a seed -- no resampling, no extra
    randomness. ``None`` for an empty sample: no cases, no interval.
    """

    if n < 0 or successes < 0 or successes > n:
        raise ValueError("need 0 <= successes <= n and n >= 0")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be strictly between 0 and 1")
    if n == 0:
        return None
    z = NormalDist().inv_cdf(0.5 + level / 2.0)
    share, z2 = successes / n, z * z
    spread = 1.0 + z2 / n
    centre = (share + z2 / (2.0 * n)) / spread
    half = z * math.sqrt(share * (1.0 - share) / n + z2 / (4.0 * n * n)) / spread
    return {"low": round(max(0.0, centre - half), 6),
            "high": round(min(1.0, centre + half), 6),
            "level": level, "method": "wilson"}


def _single_hop_summary(cases: Sequence[Dict[str, Any]], k: int) -> Dict[str, Any]:
    hits = sum(1 for case in cases if case["passed"])
    return {"n": len(cases), "k": k, "recall_at_5": hits / len(cases) if cases else 0.0,
            "ci": wilson_interval(hits, len(cases)), "cases": list(cases)}


def _abstention_summary(cases: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    correct = sum(1 for case in cases if case["passed"])
    return {"n": len(cases), "accuracy": correct / len(cases) if cases else 0.0,
            "floor": ABSTAIN_SCORE_FLOOR,
            "max_top_score": max((case["top_score"] for case in cases), default=0.0),
            "ci": wilson_interval(correct, len(cases)), "cases": list(cases)}


def _supersession_summary(cases: Sequence[Dict[str, Any]], k: int) -> Dict[str, Any]:
    """The two supersession numbers: was the current claim found, and was the
    stale one revived. ``accuracy`` is the fraction that got both right."""

    hits = sum(1 for case in cases if case["rank"] is not None)
    clean = sum(1 for case in cases if case["passed"])
    return {"n": len(cases), "k": k,
            "recall_at_5": hits / len(cases) if cases else 0.0,
            "accuracy": clean / len(cases) if cases else 0.0,
            "stale_revived": sum(1 for case in cases if case["stale_revived"]),
            "ci": wilson_interval(clean, len(cases)), "cases": list(cases)}


def _single_hop(world: Dict[str, Any], k: int) -> Dict[str, Any]:
    return _single_hop_summary(_single_hop_cases(world, k), k)


def _abstention(world: Dict[str, Any], k: int) -> Dict[str, Any]:
    return _abstention_summary(_abstention_cases(world, k))


def _report(world: Dict[str, Any], single_cases: Sequence[Dict[str, Any]],
            absent_cases: Sequence[Dict[str, Any]],
            flip_cases: Sequence[Dict[str, Any]],
            contradiction_cases: Sequence[Dict[str, Any]], *, k: int,
            min_recall: float, min_abstention: float,
            min_supersession: float) -> Dict[str, Any]:
    categories = {"single_hop": _single_hop_summary(single_cases, k),
                  "abstention": _abstention_summary(absent_cases),
                  "preference_flip": _supersession_summary(flip_cases, k),
                  "contradiction": _supersession_summary(contradiction_cases, k)}
    return {
        "suite": "memory", "model": MODEL, "seed": world["seed"],
        "sessions": len(world["sessions"]), "turns": world["turns"],
        "memories": len(world["memories"]), "categories": categories,
        "thresholds": {"min_recall": min_recall, "min_abstention": min_abstention,
                       "min_supersession": min_supersession},
        "passed": (categories["single_hop"]["recall_at_5"] >= min_recall
                   and categories["abstention"]["accuracy"] >= min_abstention
                   and categories["preference_flip"]["accuracy"] >= min_supersession
                   and categories["contradiction"]["accuracy"] >= min_supersession),
    }


def _supersession_pair(world: Dict[str, Any], k: int) -> Tuple[List[Dict[str, Any]],
                                                               List[Dict[str, Any]]]:
    return (_supersession_cases(world, k, "preference_flip"),
            _supersession_cases(world, k, "contradiction"))


def evaluate(world: Dict[str, Any], *, k: int = DEFAULT_K,
             min_recall: float = DEFAULT_MIN_RECALL,
             min_abstention: float = DEFAULT_MIN_ABSTENTION,
             min_supersession: float = DEFAULT_MIN_SUPERSESSION) -> Dict[str, Any]:
    """Score a built world and return the JSON-shaped report."""

    flip_cases, contradiction_cases = _supersession_pair(
        build_supersession_world(world["seed"]), k)
    return _report(world, _single_hop_cases(world, k), _abstention_cases(world, k),
                   flip_cases, contradiction_cases,
                   k=k, min_recall=min_recall, min_abstention=min_abstention,
                   min_supersession=min_supersession)


def run_memory_suite(seed: int = DEFAULT_SEED, *, k: int = DEFAULT_K,
                     min_recall: Optional[float] = DEFAULT_MIN_RECALL,
                     min_abstention: float = DEFAULT_MIN_ABSTENTION,
                     min_supersession: float = DEFAULT_MIN_SUPERSESSION,
                     holdout: Optional[float] = None) -> Dict[str, Any]:
    """Build the seeded world and score it; the CLI's one entry point.

    With ``holdout`` (a fraction in ``(0, 1)``) the 66 id-bearing cases are
    partitioned by :func:`lares.holdout.partition` on their ids: only the kept
    cases are scored, and the report gains a ``holdout`` block naming the seed,
    the fraction, the algorithm, the counts and the withheld ids. The seed is
    the same one that builds the world, so a reader can re-run the partition.
    """

    if min_recall is None:
        min_recall = DEFAULT_MIN_RECALL
    world = build_world(seed)
    single_cases = _single_hop_cases(world, k)
    absent_cases = _abstention_cases(world, k)
    flip_cases, contradiction_cases = _supersession_pair(build_supersession_world(seed), k)
    if holdout is None:
        return _report(world, single_cases, absent_cases, flip_cases, contradiction_cases,
                       k=k, min_recall=min_recall, min_abstention=min_abstention,
                       min_supersession=min_supersession)
    kept, withheld = partition(single_cases + absent_cases + flip_cases
                               + contradiction_cases, seed, holdout)
    kept_ids = {case["id"] for case in kept}
    report = _report(world,
                     [case for case in single_cases if case["id"] in kept_ids],
                     [case for case in absent_cases if case["id"] in kept_ids],
                     [case for case in flip_cases if case["id"] in kept_ids],
                     [case for case in contradiction_cases if case["id"] in kept_ids],
                     k=k, min_recall=min_recall, min_abstention=min_abstention,
                     min_supersession=min_supersession)
    report["holdout"] = {
        "seed": seed,
        "fraction": holdout,
        "algorithm": HOLDOUT_ALGORITHM,
        "scored": len(kept),
        "held_out": len(withheld),
        "total": len(kept) + len(withheld),
        "held_out_ids": [case["id"] for case in withheld],
    }
    return report


def format_memory(report: Dict[str, Any]) -> str:
    """Human report; failing cases name the question and why they failed."""

    lines = ["Memory suite (%d sessions, %d turns, %d memories, seed %d)"
             % (report["sessions"], report["turns"], report["memories"], report["seed"]),
             "=" * 60]
    categories = report["categories"]
    single, absent = categories["single_hop"], categories["abstention"]
    flip, contradiction = categories["preference_flip"], categories["contradiction"]
    for case in single["cases"]:
        lines.append("%s single_hop rank=%s %s"
                     % ("PASS" if case["passed"] else "FAIL", case["rank"], case["question"]))
    for case in absent["cases"]:
        lines.append("%s abstention score=%.3f %s"
                     % ("PASS" if case["passed"] else "FAIL", case["top_score"],
                        case["question"]))
    for case in flip["cases"] + contradiction["cases"]:
        lines.append("%s %s rank=%s stale=%s %s"
                     % ("PASS" if case["passed"] else "FAIL", case["category"],
                        case["rank"], "revived" if case["stale_revived"] else "none",
                        case["question"]))
    failed = (len([c for c in single["cases"] if not c["passed"]])
              + len([c for c in absent["cases"] if not c["passed"]]))
    lines.append("recall@5 %.3f (n=%d) / abstention %.3f (n=%d), %d checks, %d failed"
                 % (single["recall_at_5"], single["n"], absent["accuracy"], absent["n"],
                    single["n"] + absent["n"], failed))
    lines.append("%d%% CI (wilson): recall@5 %s / abstention %s"
                 % (round(100 * CI_LEVEL), _span(single["ci"]), _span(absent["ci"])))
    lines.append("flip %.3f (n=%d) / contradiction %.3f (n=%d), %d checks, %d stale revived"
                 % (flip["accuracy"], flip["n"], contradiction["accuracy"], contradiction["n"],
                    flip["n"] + contradiction["n"],
                    flip["stale_revived"] + contradiction["stale_revived"]))
    lines.append("%d%% CI (wilson): flip %s / contradiction %s"
                 % (round(100 * CI_LEVEL), _span(flip["ci"]), _span(contradiction["ci"])))
    return "\n".join(lines)


def _span(ci: Optional[Dict[str, Any]]) -> str:
    return "n/a" if ci is None else "[%.3f, %.3f]" % (ci["low"], ci["high"])
