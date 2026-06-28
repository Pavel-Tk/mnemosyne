"""The parameter registry — declarative specs for every tunable in the pipeline.

Each ParamSpec carries enough metadata for the external eval/tuning layer to
explore and adjust it safely: type, default, allowed range/choices, the stage it
belongs to, whether it's tunable, and whether it's a guardrail-protected metric
the optimizer must not trade away.

Adding a new tunable = adding a ParamSpec here. Nothing else hard-codes constants.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

# McAdams levels used for per-level params (decay half-lives, etc.)
LEVELS = ["trait", "goal", "value", "narrative", "role", "state", "relation"]
LEAN_LABELS = ["speculative", "plausible", "likely", "well-supported", "established"]
VOLUME_LABELS = ["thin", "solid", "contested"]


@dataclass(frozen=True)
class ParamSpec:
    name: str
    stage: str
    type: str  # "float" | "int" | "enum" | "bool" | "text" | "list"
    default: Any
    description: str
    min: Optional[float] = None
    max: Optional[float] = None
    choices: Optional[list] = None
    tunable: bool = True
    guardrail_protected: bool = False

    def clamp(self, value: Any) -> Any:
        """Coerce + clamp a candidate value into the declared domain.

        Raises ValueError for enum/bool violations; clamps numeric to [min, max].
        """
        if self.type == "float":
            v = float(value)
            if self.min is not None:
                v = max(self.min, v)
            if self.max is not None:
                v = min(self.max, v)
            return v
        if self.type == "int":
            v = int(value)
            if self.min is not None:
                v = max(int(self.min), v)
            if self.max is not None:
                v = min(int(self.max), v)
            return v
        if self.type == "bool":
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes", "on"}
            return bool(value)
        if self.type == "enum":
            if self.choices is not None and value not in self.choices:
                raise ValueError(f"{self.name}={value!r} not in {self.choices}")
            return value
        # text / list: pass through
        return value


def _p(*args, **kwargs) -> ParamSpec:
    return ParamSpec(*args, **kwargs)


_SPECS: list[ParamSpec] = [
    # --- Extraction / ingest -------------------------------------------------
    _p("extractor_model", "extraction", "text", "openrouter/owl-alpha",
       "OpenRouter model id used to extract + classify evidence atoms."),
    _p("extractor_temperature", "extraction", "float", 0.1,
       "Sampling temperature for extraction (low = stable classification).",
       min=0.0, max=1.5),
    _p("ingest_batch_token_budget", "extraction", "int", 1000,
       "Accumulate events until ~this many tokens, then derive as a batch.",
       min=100, max=8000),
    _p("max_atoms_per_event", "extraction", "int", 8,
       "Cap on evidence atoms extracted from a single event.", min=1, max=50),
    _p("atom_accept_confidence", "extraction", "float", 0.5,
       "Minimum extractor self-reported confidence to keep an atom.", min=0.0, max=1.0),
    _p("exemplar_set_id", "extraction", "text", "default",
       "Which calibration exemplar set anchors extraction prompts."),
    _p("exemplar_count", "extraction", "int", 4,
       "Number of few-shot exemplars injected into extraction prompts.", min=0, max=20),
    _p("extraction_prompt_id", "extraction", "text", "default",
       "Which extraction prompt template variant to use."),
    _p("enabled_relation_types", "extraction", "list",
       ["supports", "undermining", "rebutting", "undercutting", "contextualizes"],
       "Which ASPIC+ relation types the extractor may assign."),

    # --- Entity resolution ---------------------------------------------------
    _p("entity_merge_similarity", "entity_resolution", "float", 0.86,
       "Cosine-similarity threshold to merge a mention into an existing entity.",
       min=0.5, max=0.99),
    _p("name_vs_embedding_weight", "entity_resolution", "float", 0.5,
       "Blend of exact-name match vs embedding similarity in resolution (0=embed, 1=name).",
       min=0.0, max=1.0),
    _p("alias_fuzzy_threshold", "entity_resolution", "float", 0.85,
       "Fuzzy string-match threshold for alias matching.", min=0.5, max=1.0),
    _p("min_evidence_to_create_entity", "entity_resolution", "int", 1,
       "Atoms required before a brand-new entity is materialized.", min=1, max=10),

    # --- Evidence weighting (subjective logic) -------------------------------
    _p("strength_weight_weak", "belief", "float", 1.0,
       "Evidence mass contributed by a 'weak' atom.", min=0.1, max=10.0),
    _p("strength_weight_moderate", "belief", "float", 2.0,
       "Evidence mass contributed by a 'moderate' atom.", min=0.1, max=20.0),
    _p("strength_weight_strong", "belief", "float", 4.0,
       "Evidence mass contributed by a 'strong' atom.", min=0.1, max=40.0),
    _p("prior_weight_W", "belief", "float", 2.0,
       "Subjective-logic non-informative prior weight (higher = more cautious).",
       min=0.5, max=20.0),
    _p("base_rate_a", "belief", "float", 0.0,
       "Base rate a in projected lean E = b + a*u. Default 0 => lean reflects "
       "evidential belief only (no-evidence reads as speculative); raise to let "
       "uncertainty project toward the prior.", min=0.0, max=1.0),
    _p("single_observation_cap", "belief", "float", 2.0,
       "Max evidence mass any single source/event can contribute (anti spontaneous-trait-inference).",
       min=0.1, max=40.0),
    _p("undercutting_discount_factor", "belief", "float", 0.5,
       "Multiplier applied to an atom's weight per undercutting attack on it (0..1).",
       min=0.0, max=1.0),
    _p("fusion_correlation_window_hours", "belief", "float", 24.0,
       "Atoms from the same source within this window are treated as correlated.",
       min=0.0, max=8760.0),
    _p("correlated_fusion_mode", "belief", "enum", "average",
       "How correlated atoms combine: average (count ~once) or cumulative.",
       choices=["average", "cumulative"]),
    _p("contextualizes_influence", "belief", "float", 0.0,
       "Direct belief mass from a 'contextualizes' atom (default 0 = metadata only).",
       min=0.0, max=2.0),

    # --- Label rubric (opinion -> 2D qualitative labels) ---------------------
    _p("lean_thresholds", "labels", "list", [0.2, 0.4, 0.6, 0.8],
       "Four ascending E cut-points splitting the 5 lean buckets."),
    _p("uncertainty_thin_threshold", "labels", "float", 0.5,
       "Uncertainty u at/above which a belief is labelled 'thin'.", min=0.0, max=1.0),
    _p("contested_conflict_threshold", "labels", "float", 0.25,
       "min(belief, disbelief) at/above which a belief is 'contested'.", min=0.0, max=1.0),
    _p("accepted_threshold", "labels", "float", 0.7,
       "Belief mass at/above which status = ACCEPTED (when not contested).", min=0.0, max=1.0),
    _p("rejected_threshold", "labels", "float", 0.3,
       "Disbelief mass at/above which status = REJECTED (when not contested).", min=0.0, max=1.0),

    # --- Cognitive update rules ---------------------------------------------
    _p("trait_min_distinct_contexts", "cognitive", "int", 2,
       "Distinct contexts required before a trait belief may exceed the uncorroborated cap.",
       min=1, max=10),
    _p("distinct_context_window_hours", "cognitive", "float", 12.0,
       "Atoms closer together than this count as the same context.", min=0.0, max=8760.0),
    _p("trait_uncorroborated_lean_cap", "cognitive", "enum", "plausible",
       "Max lean a single-context trait belief may reach.", choices=LEAN_LABELS),
    _p("single_obs_max_lean", "cognitive", "enum", "plausible",
       "Max lean a belief backed by one observation may reach.", choices=LEAN_LABELS),
    _p("disconfirming_weight_ratio", "cognitive", "float", 1.0,
       "Weight multiplier on dis-confirming evidence (1.0 = symmetric; bias guard).",
       min=0.1, max=5.0),
    _p("negativity_multiplier", "cognitive", "float", 1.0,
       "Multiplier on negative-valence evidence (1.0 = off; exposed for tuning).",
       min=0.1, max=5.0),
    _p("primacy_weight", "cognitive", "float", 0.0,
       "Extra weight on earliest evidence (0 = off; bias guard).", min=0.0, max=2.0),

    # --- Decay ---------------------------------------------------------------
    _p("half_life_trait_days", "decay", "float", 730.0, "Evidence half-life for trait beliefs.", min=1.0, max=36500.0),
    _p("half_life_goal_days", "decay", "float", 90.0, "Evidence half-life for goal beliefs.", min=1.0, max=36500.0),
    _p("half_life_value_days", "decay", "float", 365.0, "Evidence half-life for value beliefs.", min=1.0, max=36500.0),
    _p("half_life_narrative_days", "decay", "float", 180.0, "Evidence half-life for narrative beliefs.", min=1.0, max=36500.0),
    _p("half_life_role_days", "decay", "float", 365.0, "Evidence half-life for role beliefs.", min=1.0, max=36500.0),
    _p("half_life_state_days", "decay", "float", 14.0, "Evidence half-life for state/mood beliefs.", min=0.5, max=3650.0),
    _p("half_life_relation_days", "decay", "float", 365.0, "Evidence half-life for relation beliefs.", min=1.0, max=36500.0),
    _p("decay_function", "decay", "enum", "exponential", "Decay shape.", choices=["exponential", "none"]),
    _p("decay_floor", "decay", "float", 0.05, "Minimum residual fraction an atom's weight decays to.", min=0.0, max=1.0),
    _p("decay_enabled", "decay", "bool", True, "Master switch for temporal decay."),

    # --- Retrieval / recall --------------------------------------------------
    _p("vector_top_k", "retrieval", "int", 12, "Vector neighbours fetched per recall.", min=1, max=200),
    _p("vector_max_distance", "retrieval", "float", 0.6, "Max cosine distance for a vector hit.", min=0.0, max=2.0),
    _p("graph_traversal_depth", "retrieval", "int", 2, "Hops of entity/relation traversal during recall.", min=0, max=6),
    _p("hybrid_vector_weight", "retrieval", "float", 0.5, "Vector contribution to hybrid ranking.", min=0.0, max=1.0),
    _p("hybrid_graph_weight", "retrieval", "float", 0.3, "Graph contribution to hybrid ranking.", min=0.0, max=1.0),
    _p("hybrid_recency_weight", "retrieval", "float", 0.2, "Recency contribution to hybrid ranking.", min=0.0, max=1.0),
    _p("card_max_beliefs", "retrieval", "int", 6, "Max beliefs shown per entity belief-card.", min=1, max=40),
    _p("card_token_budget", "retrieval", "int", 600, "Soft token budget for the always-loaded cards block.", min=50, max=8000),
    _p("card_levels_included", "retrieval", "list", ["trait", "goal", "value", "role", "relation"],
       "Which McAdams levels surface in always-loaded cards."),
    _p("card_min_lean", "retrieval", "enum", "plausible", "Minimum lean for a belief to surface on a card.", choices=LEAN_LABELS),
    _p("evaluator_model", "retrieval", "text", "openrouter/owl-alpha", "Model for the read-time evaluator explanation."),
    _p("evaluator_reasoning_tier", "retrieval", "enum", "medium",
       "Evaluator depth/cost tier.", choices=["minimal", "low", "medium", "high", "max"]),
    _p("evaluator_temperature", "retrieval", "float", 0.2, "Evaluator sampling temperature.", min=0.0, max=1.5),

    # --- Dream-time ----------------------------------------------------------
    _p("dream_trigger", "dream", "enum", "session_end",
       "What triggers dream-time consolidation.", choices=["session_end", "idle", "cron", "manual"]),
    _p("dream_frequency_hours", "dream", "float", 8.0,
       "Minimum hours between scheduled dream-time runs.", min=0.1, max=168.0),
    _p("entity_dedup_threshold", "dream", "float", 0.9, "Similarity to merge two entities in dream-time.", min=0.5, max=0.99),
    _p("hypothesis_dedup_threshold", "dream", "float", 0.88, "Similarity to merge two hypotheses.", min=0.5, max=0.99),
    _p("higher_order_inference_aggressiveness", "dream", "float", 0.4,
       "How readily dream-time forms abductive/inductive higher-order hypotheses.", min=0.0, max=1.0),
    _p("consolidation_model", "dream", "text", "openrouter/owl-alpha", "Model for dream-time consolidation."),
    _p("prune_representation_min_evidence", "dream", "int", 1,
       "Drop observer->observed representations with fewer than this many live atoms.", min=0, max=20),
    _p("prediction_generation_rate", "dream", "float", 0.3,
       "Fraction of eligible beliefs that spawn a testable prediction.", min=0.0, max=1.0),
    _p("prediction_horizon_days", "dream", "float", 30.0, "Default horizon for a generated prediction.", min=1.0, max=3650.0),

    # --- Proactivity / salience / retention ----------------------------------
    _p("diff_salience_threshold", "proactivity", "float", 0.2,
       "Minimum change magnitude (in E) to surface a belief diff proactively.", min=0.0, max=1.0),
    _p("max_diffs_per_turn", "proactivity", "int", 3, "Max proactive diffs injected per turn.", min=0, max=20),
    _p("importance_weight_surprise", "proactivity", "float", 0.4, "Salience weight: surprise / prediction-error.", min=0.0, max=1.0),
    _p("importance_weight_stakes", "proactivity", "float", 0.3, "Salience weight: stakes / consequence.", min=0.0, max=1.0),
    _p("importance_weight_identity", "proactivity", "float", 0.2, "Salience weight: identity-relevance.", min=0.0, max=1.0),
    _p("importance_weight_recurrence", "proactivity", "float", 0.1, "Salience weight: recurrence.", min=0.0, max=1.0),
    _p("proactivity_enabled", "proactivity", "bool", True, "Master switch for proactive diffs."),
    _p("max_active_entities", "retention", "int", 50, "Entities kept in the always-loaded card set.", min=1, max=1000),
    _p("retention_min_lean", "retention", "enum", "speculative",
       "Beliefs below this lean become eligible for archival.", choices=LEAN_LABELS),
    _p("forget_uncertainty_threshold", "retention", "float", 0.95,
       "Decayed beliefs whose uncertainty exceeds this are archived.", min=0.0, max=1.0),
]

PARAMS: dict[str, ParamSpec] = {s.name: s for s in _SPECS}


def half_life_param_for_level(level: str) -> str:
    """Map a McAdams level to its decay half-life parameter name."""
    name = f"half_life_{level}_days"
    return name if name in PARAMS else "half_life_trait_days"
