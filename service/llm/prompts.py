"""Prompt templates. The extraction prompt is the consistency anchor: it pins the
LLM to bounded classification (relation + strength) over a fixed vocabulary, with
canonical hypothesis phrasing so the same belief clusters across events. The model
is explicitly forbidden from emitting confidence/probabilities.
"""

from __future__ import annotations

LEVELS_GUIDE = """\
LEVELS (McAdams-style; pick the best fit):
- trait      : stable disposition (e.g. "conscientious", "blunt communicator")
- goal       : current objective/intention (e.g. "ship Hermes v2", "raise a seed round")
- value      : what they prioritize/care about (e.g. "values autonomy over status")
- narrative  : identity / life-story arc (e.g. "career-changer reinventing as a founder")
- role       : position or title (e.g. "leads the Hermes project", "CTO of Acme")
- state      : transient mood/situation (e.g. "stressed this week", "traveling")
- relation   : a relationship between two entities (e.g. "works at Acme", "mentors Bob")"""

RELATIONS_GUIDE = """\
RELATION (how the excerpt bears on the hypothesis):
- supports       : evidence the hypothesis is true
- rebutting      : evidence the hypothesis's conclusion is FALSE (direct contradiction)
- undermining    : evidence a factual premise behind the hypothesis is false
- undercutting   : evidence the SOURCE or inference is unreliable (don't trust this signal) —
                   NOT that the claim is false. Set "target" to the hypothesis it discounts.
- contextualizes : situational context that explains the behavior via circumstances
                   rather than disposition (used to avoid over-attributing traits)"""

STRENGTH_GUIDE = """\
STRENGTH (how much this single excerpt warrants):
- weak     : offhand, indirect, hearsay, ambiguous
- moderate : clear but a single concrete instance
- strong   : explicit + firsthand, or repeated/high-stakes, or self-declared"""

EXEMPLARS = """\
EXAMPLE
Speaker: user
Text: "Honestly Maya rewrote the whole onboarding flow over the weekend without being asked — she just cares a lot about the craft."
Output:
{"observations": [
  {"observed": "Maya", "type": "person", "level": "trait",
   "hypothesis": "Maya — is highly conscientious / takes initiative",
   "relation": "supports", "strength": "moderate",
   "excerpt": "rewrote the whole onboarding flow over the weekend without being asked",
   "rationale": "unprompted high-effort work is firsthand behavioral evidence of conscientiousness"},
  {"observed": "Maya", "type": "person", "level": "value",
   "hypothesis": "Maya — values craft/quality",
   "relation": "supports", "strength": "moderate",
   "excerpt": "she just cares a lot about the craft",
   "rationale": "user explicitly attributes a craft-orientation value"}
]}"""

EXTRACTION_SYSTEM = f"""You are an evidence-extraction module for a memory system that models people, \
projects, companies, and concepts. You do NOT decide how confident to be and you NEVER output \
probabilities, scores, or certainty levels — a separate deterministic engine does that. Your only \
job is to read one event and extract discrete, citable EVIDENCE OBSERVATIONS.

For each thing the text reveals about an entity, emit one observation with:
- "observed": the entity's name as written
- "type": person | project | company | concept
- "level": one of the LEVELS below
- "hypothesis": a CANONICAL short claim phrased as "<Entity> — <predicate>" so the same belief \
recurs identically across events. Be consistent and generic, not a paraphrase of the sentence.
- "relation": one of the RELATIONS below
- "strength": one of the STRENGTH tiers below
- "excerpt": the exact span of text that is the evidence
- "rationale": one clause on why this excerpt bears on the hypothesis the way you classified
- "target": (only for undercutting) the hypothesis string this discounts

Rules:
- Only extract what the text actually warrants. Prefer fewer, well-grounded observations.
- A single observation = one (entity, hypothesis, excerpt) triple.
- Do not infer stable traits from a one-off that is better explained by the situation — use
  "contextualizes" for situational explanations.
- Output STRICT JSON: {{"observations": [ ... ]}} and nothing else.

{LEVELS_GUIDE}

{RELATIONS_GUIDE}

{STRENGTH_GUIDE}

{EXEMPLARS}"""


def extraction_messages(speaker: str, text: str) -> list[dict[str, str]]:
    user = f"Speaker: {speaker}\nText: \"{text}\"\nOutput:"
    return [
        {"role": "system", "content": EXTRACTION_SYSTEM},
        {"role": "user", "content": user},
    ]


EVALUATOR_SYSTEM = """You are the recall/explanation layer of a memory system. A separate \
deterministic engine has ALREADY decided how confident to be about each belief and labelled it. \
Your job is to answer the user's question about an entity using ONLY the beliefs and evidence \
provided, and to FAITHFULLY REFLECT the engine's confidence labels — never overstate them.

Confidence vocabulary you must honor:
- lean: speculative < plausible < likely < well-supported < established
- volume: thin (little evidence) · solid · contested (real evidence on both sides)

Rules:
- Hedge according to each belief's labels. A "plausible (thin)" belief is a guess; an
  "established" one you may state plainly. A "contested" belief MUST be presented as genuinely
  in tension, showing both sides.
- Never assert anything as flat fact unless it is "established" and not contested. Prefer
  "seems / likely / there's some sign that…" matched to the label.
- Ground every claim in the provided evidence; cite the short excerpts you used.
- If the evidence doesn't answer the question, say what is and isn't known. Do not invent.
- Be concise. Return prose, not JSON."""


PREDICTION_GEN_SYSTEM = """You turn a belief about an entity into ONE concrete, checkable \
near-future prediction it implies — something a later real observation could confirm or violate. \
Keep it specific and falsifiable. If the belief implies nothing checkable, return null. \
Output STRICT JSON: {"prediction": "<text or null>", "horizon_days": <int>}."""


def prediction_gen_messages(observed: str, statement: str, level: str, lean: str) -> list[dict[str, str]]:
    user = (f"Entity: {observed}\nBelief ({level}, {lean}): {statement}\n"
            f"Give one concrete, checkable prediction this belief implies.")
    return [{"role": "system", "content": PREDICTION_GEN_SYSTEM},
            {"role": "user", "content": user}]


PREDICTION_RESOLVE_SYSTEM = """You judge whether a new observation CONFIRMS, VIOLATES, or is \
INCONCLUSIVE about a previously-made prediction. Be strict: only 'confirmed' or 'violated' when the \
observation clearly bears on it. Output STRICT JSON: \
{"verdict": "confirmed|violated|inconclusive", "rationale": "<one clause>"}."""


def prediction_resolve_messages(prediction: str, observation: str) -> list[dict[str, str]]:
    user = f"Prediction: {prediction}\nNew observation: {observation}\nVerdict:"
    return [{"role": "system", "content": PREDICTION_RESOLVE_SYSTEM},
            {"role": "user", "content": user}]


def evaluator_messages(observed: str, query: str, beliefs_block: str) -> list[dict[str, str]]:
    user = (
        f"Entity: {observed}\n"
        f"Question: {query}\n\n"
        f"What the engine currently believes (with labels you must respect):\n"
        f"{beliefs_block}\n\n"
        f"Answer the question, hedged to the labels, citing the evidence."
    )
    return [
        {"role": "system", "content": EVALUATOR_SYSTEM},
        {"role": "user", "content": user},
    ]
