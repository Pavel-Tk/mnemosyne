================================================================================

                              M N E M O S Y N E

        A memory that thinks in hypotheses, not facts.

================================================================================


THE PROBLEM
--------------------------------------------------------------------------------
Every "AI memory" system on the market stores facts and hands them back. Ask it
who someone is and it recites. But that's not how knowing a person works. Real
understanding is provisional: a web of hunches, each held with a different grip,
constantly revised as new evidence lands. "I think she's detail-obsessed — though
that's mostly one project." "He seemed checked out, but that was one bad week."

Today's agents don't do this. They either forget, or they assert. Both are wrong.

Mnemosyne is a memory layer that holds beliefs the way a thoughtful person does:
uncertain, evidenced, and always updating.


WHAT IT IS
--------------------------------------------------------------------------------
Mnemosyne builds a living model of the people, projects, companies, and concepts
in your life — and plugs straight into your AI agent (built for the Nous Research
Hermes agent). Every belief it forms is a *hypothesis* with:

  * a LEAN          speculative -> plausible -> likely -> well-supported -> established
  * a VOLUME        thin (little evidence) . solid . contested (evidence both ways)
  * a trail of EVIDENCE, each piece cited, dated, and classified

Nothing is ever stated as flat fact unless the evidence has truly earned it. And
when you ask "what do I know about Alice?", it answers the way a careful friend
would — hedged exactly to what it actually knows, citing why.


THE BIG IDEA: THE LLM NEVER GUESSES A NUMBER
--------------------------------------------------------------------------------
The fatal flaw in LLM memory is asking the model "how confident are you?" Models
hallucinate confidence and it drifts silently over time. Mnemosyne refuses to do
this.

The language model has exactly one job: read an event and extract discrete,
citable evidence — classifying each piece (does it support, rebut, undermine, or
undercut a claim? weak, moderate, or strong?). That's it. Bounded, auditable,
the kind of task LLMs are reliable at.

A deterministic engine — grounded in SUBJECTIVE LOGIC, a Bayesian formalism —
then computes the confidence. Same evidence in, same belief out, every single
time. No fabricated probabilities. No silent drift. Fully explainable down to the
exact quote that moved the needle.

It's Bayesian in spirit and in math, without ever trusting the model to do
arithmetic it can't.


GROUNDED IN HOW MINDS ACTUALLY WORK
--------------------------------------------------------------------------------
Mnemosyne borrows from decades of cognitive science, not vibes:

  * It won't over-read a single moment. One impressive act stays "plausible (thin)"
    until corroborated — the way good judgment resists snap conclusions.
    (Spontaneous-trait-inference caution.)

  * It tells a stable trait from a bad day. A scattered meeting becomes a transient
    STATE, not a verdict on the person. (Kelley's attribution theory.)

  * It models people in layers — traits, goals, values, narrative, plus warmth and
    competence. (McAdams; the Stereotype Content Model.)

  * It tracks theory of mind. Not just what YOU believe about Alice, but what Alice
    believes about Bob.

  * It self-corrects against reality. Beliefs imply predictions; when life confirms
    or violates one, that outcome becomes strong new evidence.
    (Violation of Expectation / predictive processing.)

  * Beliefs go stale on purpose. Evidence decays at a rate tuned to its kind — a
    mood fades in weeks, a character trait over years.


IT GETS SMARTER ON ITS OWN
--------------------------------------------------------------------------------
Mnemosyne exposes 77 tunable parameters — every knob that governs how it weighs,
decays, and labels evidence — through a versioned, guardrailed, hierarchical
interface (global -> per-type -> per-person). An external evaluation loop can
backtest the memory against real life ("given what we knew before, did we predict
what she actually did?") and tune the pipeline to remember what matters most to
you — without ever being able to trade away consistency or calibration.

A memory layer that learns how to remember.


WHAT MAKES IT DIFFERENT
--------------------------------------------------------------------------------
  Mem0, Zep, Letta, Honcho        Mnemosyne
  -----------------------         -------------------------------------------
  store facts / text chunks       stores hypotheses with for/against evidence
  one confidence number (or none) two honest axes: lean x contestedness
  LLM-scored or unscored          deterministic engine; LLM only classifies
  overwrites on contradiction     surfaces contestedness; never silently flips
  static knobs                    77 self-tunable parameters with guardrails
  facts don't age                 evidence decays by psychological kind


UNDER THE HOOD
--------------------------------------------------------------------------------
  * Standalone FastAPI service, local-first, your data stays yours
  * Postgres + pgvector for the relational + vector graph
  * Local embeddings; any OpenRouter model for extraction/explanation
  * Drop-in Hermes memory plugin (prefetch + ingest + tools + dream-time)
  * Bi-temporal evidence (event time vs. ingestion time); nothing is ever deleted

The deterministic core ships with a full correctness test suite. The belief math
is verifiable, line by line, without a single API call.


--------------------------------------------------------------------------------
Most memory systems try to be a better database.
Mnemosyne tries to be a better judge of character.
--------------------------------------------------------------------------------
