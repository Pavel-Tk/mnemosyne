# Mnemosyne

A Bayesian-qualitative memory layer for the [Hermes agent](https://github.com/nousresearch/hermes-agent).
It builds evolving, uncertainty-aware representations of the people, projects,
companies, and concepts in your life — as continuously-revised hypotheses with
explicit for/against evidence, **never asserted outright**.

See the full design in `../../../Users/ptkac/.claude/plans/i-want-to-buzzing-tide.md`.

## Core idea

The LLM **never assigns confidence.** It only extracts evidence and classifies
each atom (relation + strength), grounded in cited text. A deterministic
**subjective-logic** engine turns that evidence into an opinion
`(belief, disbelief, uncertainty)`, mapped to **2D qualitative labels**:

- `lean`: speculative → plausible → likely → well-supported → established
- `volume`: thin · solid · contested

Same evidence ⇒ same label, by construction — so labels are consistent across
beliefs and across time.

## Layout

```
service/
  belief/        # the deterministic engine (subjective logic + labels)  ✅ built + tested
  params/        # tunable parameter registry (77 knobs) + hierarchical resolver  ✅ built
  db/            # SQLAlchemy data model (entities/representations/hypotheses/events/evidence/...)  ✅
  config.py      # infra settings (db url, OpenRouter, embed model)  ✅
  llm/           # OpenRouter client + prompts            (Phase 1)
  ingest/        # event envelope + ingest-time deriver   (Phase 1)
  evaluator/     # read-time evaluator (explains status)  (Phase 2)
  dream/         # consolidation, decay, predictions, cards, diff  (Phase 3-4)
  api/           # FastAPI: /events /recall /query /params /metrics  (Phase 2+)
hermes_plugin/   # the Hermes MemoryProvider plugin        (Phase 1)
tests/           # belief-engine correctness suite  ✅ 8/8 passing
```

## Quick start (engine only — no infra needed)

```bash
python tests/test_belief_engine.py      # 8/8 passing
python -c "from service.params import PARAMS; print(len(PARAMS), 'tunable params')"
```

## Full stack (later phases)

```bash
docker compose up -d                     # Postgres + pgvector
cp .env.example .env                     # add your OpenRouter key
pip install -e ".[dev]"
uvicorn service.app:app --port 8077
```

Then install the plugin into `~/.hermes/plugins/mnemosyne/` and run
`hermes memory setup`.
