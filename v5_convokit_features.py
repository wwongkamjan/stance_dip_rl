"""
v5_convokit_features.py

Convokit-based language feature extractor (v5) for stance prediction.
Replaces v1's AMR-based build_language_feedback() with three convokit components:

  1. TextParser            — spaCy dependency parse, prerequisite for PolitenessStrategies
  2. PolitenessStrategies  — binary strategy indicators (e.g. hedges, deference, gratitude)
  3. PromptTypes           — LDA/NMF topic-type distributions; MUST be fit() before transform()
  4. Coordination          — asymmetric linguistic accommodation scores per dyad direction

──────────────────────────────────────────────────────────────────────────────
FEATURE LAYOUT  per opponent row  (N_V5_PER_OPP dims in POWER_TO_INDEX order)
──────────────────────────────────────────────────────────────────────────────
  [0  : N_POL]               Politeness strategy averages,  opp→rl_power messages
  [N_POL : N_POL+N_PT]       Prompt-type distribution avg, opp→rl_power messages
  [N_POL+N_PT : -N_STATS]    Coordination scores, opp mirrors rl_power's language
                             (N_COORD categories; 0-vector when not enough data)
  [-N_STATS : ]              Message stats: (count_norm, avg_len_norm, has_message)

Defaults
  N_POL   = 19   (standard PolitenessStrategies output count)
  N_PT    = 8    (PromptTypes n_types — see hyperparameter notes below)
  N_COORD = 9    (convokit coordination marker categories)
  N_STATS = 3
  N_V5_PER_OPP = 39     →   LANG_DIM_V5 = 7 × 39 = 273
  Policy net input_dim  = board_dim(256) + stances(7) + 273 = 536

──────────────────────────────────────────────────────────────────────────────
HYPERPARAMETER NOTES
──────────────────────────────────────────────────────────────────────────────
PromptTypes
  n_types (int, default 8)
    Number of "discourse types" discovered.  For a Diplomacy corpus of ~10k–100k
    messages: 8–12 types work well.  Below 5 → under-separation; above 20 → noise
    types dominated by game-specific proper nouns.  Start with 8, inspect via
    pipeline.inspect_prompt_types() and raise if types look synonymous.

  min_df (int or float, default 5)
    Minimum document frequency for a token to enter the vocabulary.  5 absolute
    counts is conservative for corpora with tens of thousands of messages.  Raise
    to 10–20 if vocabulary is too large and training is slow.

  max_df (float, default 0.8)
    Ignore tokens that appear in more than 80% of messages.  Filters stop-words
    and game-specific tokens like "I", "you", "FRANCE" that are everywhere.

  svd_components (int, default 25)
    Internal SVD rank before NMF clustering.  25 is appropriate for this corpus
    size; raise to 50 for corpora > 500k utterances.

  n_iter (int, default 200)
    NMF optimisation iterations.  200 is sufficient for convergence on Diplomacy
    corpora; reduce to 100 to save time during prototyping.

Coordination
  min_convo_len (int, implicit threshold)
    Controlled by Coordination(target_thresh=N): a target speaker needs at least N
    utterances addressed to them for a score to be computed.  Default target_thresh=3.
    The convokit 2.5.x built-in LIWC lexicon has 8 marker categories:
    adverb, article, auxverb, conj, ipron, ppron, preps, quant.

──────────────────────────────────────────────────────────────────────────────
GOTCHAS
──────────────────────────────────────────────────────────────────────────────
1. PromptTypes MUST be fit() on a training corpus before transform().  Calling
   transform() on an unfitted instance raises AttributeError.  The ConvokitPipeline
   class enforces this; save/load it to disk between SFT and RL runs.

2. Coordination requires the reply_to chain.  build_corpus_from_game_messages()
   sets reply_to to the most recent utterance from the OTHER speaker in the same
   dyad conversation.  If your corpus has gaps (early phases with no back-and-forth)
   the score degrades gracefully to 0.

3. Transformer ORDER matters:
   TextParser → PolitenessStrategies → PromptTypes.fit → PromptTypes.transform
   → Coordination.fit → Coordination.transform
   PolitenessStrategies reads parse trees added by TextParser; skip TextParser
   and you get all-zero politeness features.

4. Coordination is CORPUS-LEVEL.  You cannot compute it for a new dyad that was
   not in the fitted corpus.  During online RL, fall back to the zero vector for
   dyads not seen at fit time; the politeness/prompt-type features still work.

5. PromptTypes assigns a soft distribution per utterance.  For very short messages
   (< 3 tokens) the distribution is nearly uniform — this is expected.

6. Speaker identity for Coordination: we use power names as speaker IDs ("ENGLAND",
   "FRANCE", etc.), not per-game-power.  This means the model learns "how much does
   ENGLAND, as a player archetype, accommodate FRANCE?" across all games.  If you
   want per-game coordination, use "ENGLAND_game42" as the speaker ID.

7. PromptTypes minimum data: need enough PROMPTS (not just utterances) to discover
   meaningful clusters.  A prompt is any utterance that has a reply in the corpus.
   Aim for at least 200 prompt-response pairs per type; with 8 types that means
   ~1600 pairs minimum.  Check with pipeline.n_prompts_in_fit_.

──────────────────────────────────────────────────────────────────────────────
INTEGRATION SUMMARY
──────────────────────────────────────────────────────────────────────────────
SFT (offline cache building in run_bots_with_SL_training.py):
  1. Build corpus from ALL training games.
  2. pipeline.fit_transform(corpus) once.
  3. feature_table = aggregate_per_dyad_phase_direction(corpus, pipeline)
  4. In iter_offline_game(), replace build_language_feedback() call with
     lookup_v5_feedback(feature_table, game_id, phase, power) — returns (7,39).

RL (online training in run_bots_with_stance_training.py):
  1. Load fitted pipeline from disk.
  2. After each phase, call build_v5_language_feedback_online(…) which
     — builds a mini-corpus from messages seen so far in this episode,
     — transforms it with the pre-fitted pipeline (no re-fitting),
     — returns the (7, N_V5_PER_OPP) feature tensor.
"""

from __future__ import annotations

import logging
import os
import pickle
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("v5_convokit")

# ── Feature dimension constants ───────────────────────────────────────────────

N_POL            = 19    # PolitenessStrategies output count (standard convokit)
N_PT             = 8     # PromptTypes n_types (tunable — see hyperparameter notes)
N_COORD          = 8     # Coordination marker categories (convokit 2.5.x built-in LIWC)
N_STATS          = 3     # message stats: (count_norm, avg_len_norm, has_message)
N_V5_PER_OPP     = N_POL + N_PT + N_COORD + N_STATS   # = 38
LANG_DIM_V5      = 7 * N_V5_PER_OPP                   # = 266
LANG_DIM_AMR     = 63                                  # 7 × 9 AMR signals (build_language_feedback)
LANG_DIM_V5_COMBINED = LANG_DIM_AMR + LANG_DIM_V5     # = 329  (AMR ++ convokit)

# Column-slice indices within a single per-opponent row
_POL_SLICE   = slice(0,                    N_POL)
_PT_SLICE    = slice(N_POL,                N_POL + N_PT)
_COORD_SLICE = slice(N_POL + N_PT,         N_POL + N_PT + N_COORD)
_STATS_SLICE = slice(N_POL + N_PT + N_COORD, N_V5_PER_OPP)

# Canonical strategy names emitted by convokit PolitenessStrategies (v2.x).
# If your convokit version emits a different count, set N_POL at top of file.
_POLITENESS_STRATEGY_KEYS: List[str] = [
    "feature.politeness_strategy_Gratitude",
    "feature.politeness_strategy_Deference",
    "feature.politeness_strategy_Greeting",
    "feature.politeness_strategy_Positive.lexicon",
    "feature.politeness_strategy_Negative.lexicon",
    "feature.politeness_strategy_Indirect.(btw)",
    "feature.politeness_strategy_Indirect.(hedges)",
    "feature.politeness_strategy_Indirect.(please.start)",
    "feature.politeness_strategy_Indirect.(please)",
    "feature.politeness_strategy_Indirect.question",
    "feature.politeness_strategy_Direct.question",
    "feature.politeness_strategy_1st.person.start",
    "feature.politeness_strategy_1st.person",
    "feature.politeness_strategy_1st.person.pl.",
    "feature.politeness_strategy_2nd.person",
    "feature.politeness_strategy_2nd.person.start",
    "feature.politeness_strategy_You.start",
    "feature.politeness_strategy_SUBJUNCTIVE",
    "feature.politeness_strategy_INDICATIVE",
]
assert len(_POLITENESS_STRATEGY_KEYS) == N_POL, (
    f"N_POL={N_POL} but {len(_POLITENESS_STRATEGY_KEYS)} strategy keys listed"
)

# Coordination marker categories in convokit 2.5.x built-in LIWC lexicon (8 total).
_COORD_MARKER_CATS: List[str] = [
    "adverb",
    "article",
    "auxverb",
    "conj",
    "ipron",
    "ppron",
    "preps",
    "quant",
]
assert len(_COORD_MARKER_CATS) == N_COORD


# ── Diplomacy powers (duplicated here so this module is self-contained) ───────

POWERS = ["AUSTRIA", "ENGLAND", "FRANCE", "GERMANY", "ITALY", "RUSSIA", "TURKEY"]
POWER_TO_INDEX: Dict[str, int] = {p: i for i, p in enumerate(POWERS)}


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1  Corpus construction
# ═══════════════════════════════════════════════════════════════════════════════

def build_corpus_from_game_messages(
    game_id: str,
    message_history: Dict[str, List[Dict]],
) -> "Corpus":
    """
    Build a convokit Corpus from one game's message_history dict.

    message_history : {phase_name: [{sender, recipient, message, ...}, ...]}

    Corpus structure
    ──────────────────
    Conversation : one per directed dyad within the game.
      ID format : "{game_id}__{spkA}__{spkB}"   (A < B lexicographically)
    Utterance   : one per message.
      ID format : "{game_id}__{utt_index:06d}"
      reply_to  : set to the most recent utterance from the OTHER speaker in
                  the same dyad conversation (enables PromptTypes + Coordination).
    Speaker     : power name ("ENGLAND", "FRANCE", …).

    The reply_to chain defines prompt→response pairs for PromptTypes:
      prompt   = any utterance that has at least one reply
      response = the utterance that directly replies to it

    Prompt→response pairing over dyadic Diplomacy messages
    ────────────────────────────────────────────────────────
    Within a dyad A↔B, messages arrive in chronological order.  We call a pair
    (msg_i, msg_j) a prompt-response pair when:
      • msg_i.sender == A,  msg_j.sender == B  (different senders)
      • msg_j is the FIRST message from B that comes after msg_i
    This is the "immediate reply" model.  It misses cases where A sends multiple
    messages before B replies; for Diplomacy that is the common pattern and
    acceptable — the LAST message from A before B's reply is the "prompt".
    """
    from convokit import Corpus, Utterance, Speaker, Conversation

    speakers: Dict[str, Speaker] = {}
    utterances: List[Utterance] = []
    utt_index = 0

    # last utterance ID seen FROM each speaker within a given dyad conversation
    # key: (dyad_key, speaker_name) → utterance_id
    last_utt_from: Dict[Tuple[str, str], str] = {}
    # accumulates ordered list of utterance IDs per dyad
    dyad_utt_ids: Dict[str, List[str]] = defaultdict(list)

    # flatten phases into chronological utterance order
    for phase_name in sorted(message_history.keys()):
        for raw_msg in message_history[phase_name]:
            sender    = raw_msg.get("sender",    "")
            recipient = raw_msg.get("recipient", "")
            text      = raw_msg.get("message",   "")

            if not sender or not recipient or not text:
                continue
            if sender    in ("ALL", "GLOBAL"):
                continue
            if recipient in ("ALL", "GLOBAL"):
                continue

            if sender not in speakers:
                speakers[sender] = Speaker(id=sender, meta={"power": sender})

            # Dyad key: always lexicographic so A↔B and B↔A share one conversation
            dyad_key     = "__".join(sorted([sender, recipient]))
            conv_id      = f"{game_id}__{dyad_key}"
            utt_id       = f"{game_id}__{utt_index:06d}"

            # reply_to = last utterance from the OTHER speaker in this dyad
            # This is what makes PromptTypes and Coordination work.
            reply_to = last_utt_from.get((conv_id, recipient), None)

            utt = Utterance(
                id         = utt_id,
                speaker    = speakers[sender],
                conversation_id = conv_id,
                reply_to   = reply_to,
                text       = text,
                meta       = {
                    "game_id":   game_id,
                    "phase":     phase_name,
                    "sender":    sender,
                    "recipient": recipient,
                    # PromptTypes reads text via retrieve_meta(prompt_field),
                    # which looks in utt.meta — so we must store text here explicitly.
                    "utt_text":  text,
                },
            )
            utterances.append(utt)
            dyad_utt_ids[conv_id].append(utt_id)
            last_utt_from[(conv_id, sender)] = utt_id
            utt_index += 1

    if not utterances:
        return None

    corpus = Corpus(utterances=utterances)
    return corpus


def build_corpus_from_game_list(
    games: List[Dict],
) -> "Corpus":
    """
    Merge corpora from multiple games into one corpus for fitting.

    games : list of dicts with keys {"game_id": str, "message_history": dict}

    Use this to build the TRAINING corpus for pipeline.fit().
    """
    from convokit import Corpus

    sub_corpora = []
    for g in games:
        c = build_corpus_from_game_messages(g["game_id"], g["message_history"])
        if c is not None:
            sub_corpora.append(c)

    if not sub_corpora:
        raise ValueError("No messages found in any game.")

    merged = sub_corpora[0]
    for c in sub_corpora[1:]:
        merged = Corpus.merge(merged, c)
    return merged


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2  ConvokitPipeline — fit / transform / save / load
# ═══════════════════════════════════════════════════════════════════════════════

class ConvokitPipeline:
    """
    Wraps TextParser → PolitenessStrategies → PromptTypes → Coordination.

    Usage (offline / SFT)
    ─────────────────────
        pipeline = ConvokitPipeline(n_types=8, min_df=5, max_df=0.8)
        corpus   = build_corpus_from_game_list(all_training_games)
        corpus   = pipeline.fit_transform(corpus)
        pipeline.save("v5_pipeline.pkl")
        table    = aggregate_per_dyad_phase_direction(corpus, pipeline)

    Usage (online / RL)
    ───────────────────
        pipeline = ConvokitPipeline.load("v5_pipeline.pkl")
        mini_corpus = build_corpus_from_game_messages(game_id, msg_history)
        mini_corpus = pipeline.transform_only(mini_corpus)  # no re-fitting
        table    = aggregate_per_dyad_phase_direction(mini_corpus, pipeline)
    """

    # Name of the PromptTypes output_field; used to read results from corpus.
    _PT_OUTPUT_FIELD = "pt"

    def __init__(
        self,
        n_types: int   = N_PT,
        min_df:  int   = 5,
        max_df:  float = 0.8,
        svd_components: int = 25,
        verbosity: int = 0,
    ):
        self.n_types        = n_types
        self.min_df         = min_df
        self.max_df         = max_df
        self.svd_components = svd_components
        self.verbosity      = verbosity

        self._fitted = False
        # stored after fit so transform_only can use them:
        self._pt_transformer    = None
        self._coord_transformer = None
        # diagnostic: count of prompt-response pairs seen at fit time
        self.n_prompts_in_fit_: int = 0

    # ── public API ────────────────────────────────────────────────────────────

    def fit_transform(self, corpus: "Corpus") -> "Corpus":
        """
        Full offline pipeline:  parse → politeness → fit PromptTypes
        → transform PromptTypes → fit Coordination → transform Coordination.
        Returns the transformed corpus (utterance / speaker metadata updated in-place).
        """
        corpus = self._run_text_parser(corpus)
        corpus = self._run_politeness(corpus)
        corpus = self._fit_and_transform_prompt_types(corpus)
        corpus = self._fit_and_transform_coordination(corpus)
        self._fitted = True
        return corpus

    def transform_only(self, corpus: "Corpus") -> "Corpus":
        """
        Online / RL path: apply fitted transformers WITHOUT re-fitting.
        Raises RuntimeError if fit_transform() (or load()) has not been called first.
        """
        if not self._fitted:
            raise RuntimeError(
                "ConvokitPipeline has not been fitted yet. "
                "Call fit_transform() on a training corpus or load() from disk."
            )
        corpus = self._run_text_parser(corpus)
        corpus = self._run_politeness(corpus)
        corpus = self._transform_prompt_types(corpus)
        corpus = self._transform_coordination(corpus)
        return corpus

    def save(self, path: str) -> None:
        """Persist the fitted pipeline (transformers + config) to disk."""
        import dill
        state = {
            "n_types":        self.n_types,
            "min_df":         self.min_df,
            "max_df":         self.max_df,
            "svd_components": self.svd_components,
            "verbosity":      self.verbosity,
            "_fitted":        self._fitted,
            "_pt_transformer":    self._pt_transformer,
            "_coord_transformer": self._coord_transformer,
            "n_prompts_in_fit_":  self.n_prompts_in_fit_,
        }
        with open(path, "wb") as f:
            dill.dump(state, f, protocol=4)
        logger.info("Saved ConvokitPipeline to %s", path)

    @classmethod
    def load(cls, path: str) -> "ConvokitPipeline":
        import dill
        # convokit 2.5.x ConvoKitMeta.__setitem__ accesses self.index before __init__ runs
        # during dill unpickling of dict subclasses.  Patch it temporarily so that items
        # written before __init__ go directly into the underlying dict without the index check.
        try:
            from convokit.model.convoKitMeta import ConvoKitMeta as _CKM
            _orig_setitem = _CKM.__setitem__
            def _safe_setitem(self, key, value):
                if not hasattr(self, "index"):
                    dict.__setitem__(self, key, value)
                else:
                    _orig_setitem(self, key, value)
            _CKM.__setitem__ = _safe_setitem
            _patched = True
        except Exception:
            _patched = False
        try:
            with open(path, "rb") as f:
                state = dill.load(f)
        finally:
            if _patched:
                _CKM.__setitem__ = _orig_setitem
        obj = cls.__new__(cls)
        obj.__dict__.update(state)
        logger.info("Loaded ConvokitPipeline from %s (fitted=%s)", path, obj._fitted)
        return obj

    def inspect_prompt_types(self, corpus: "Corpus", top_n: int = 10) -> None:
        """
        Print the top-n tokens per discovered prompt type.
        Helpful for deciding whether n_types is too small / too large.
        Call AFTER fit_transform().
        """
        if self._pt_transformer is None or not self._fitted:
            print("Pipeline not fitted; nothing to inspect.")
            return
        pt = self._pt_transformer
        # convokit 2.5.x stores the embedding model under prompt_embedding_model
        emb = getattr(pt, "prompt_embedding_model", None)
        if emb is None:
            print("PromptTypes transformer has not been fitted yet.")
            return
        tfidf_vocab = emb.get("prompt_tfidf_vocab", None)
        type_model  = getattr(pt, "type_models", None)
        if tfidf_vocab is None or type_model is None:
            print("Cannot inspect: tfidf_vocab or type_models not found in fitted transformer.")
            return
        centroids = type_model.get("prompt_km", {}).cluster_centers_  # (n_types, svd_dim)
        # Map SVD back to term space via prompt term vectors
        term_vecs = emb.get("prompt_term_vects", None)  # (vocab, svd_dim)
        if term_vecs is None:
            print("Cannot inspect: prompt_term_vects not found.")
            return
        import numpy as np
        for i, centroid in enumerate(centroids):
            sims   = term_vecs.dot(centroid)
            top_idx = sims.argsort()[::-1][:top_n]
            words   = [tfidf_vocab[j] for j in top_idx]
            print(f"Type {i}: {', '.join(words)}")

    # ── private helpers ───────────────────────────────────────────────────────

    def _run_text_parser(self, corpus: "Corpus") -> "Corpus":
        from convokit import TextParser
        logger.info("TextParser: parsing %d utterances …", len(list(corpus.iter_utterances())))
        return TextParser(verbosity=self.verbosity).transform(corpus)

    def _run_politeness(self, corpus: "Corpus") -> "Corpus":
        from convokit import PolitenessStrategies
        logger.info("PolitenessStrategies: extracting features …")
        return PolitenessStrategies().transform(corpus)

    def _fit_and_transform_prompt_types(self, corpus: "Corpus") -> "Corpus":
        from convokit import PromptTypes

        # Count prompt-response pairs for diagnostics (utterances with a reply_to).
        n_pairs = sum(
            1 for utt in corpus.iter_utterances()
            if utt.reply_to is not None
        )
        self.n_prompts_in_fit_ = n_pairs
        logger.info(
            "PromptTypes: fitting on %d prompt-response pairs "
            "(n_types=%d, min_df=%s, max_df=%s) …",
            n_pairs, self.n_types, self.min_df, self.max_df,
        )

        # convokit 2.5.x API: prompt_field / reference_field are utterance
        # metadata keys (read via utt.retrieve_meta()); we stored "utt_text"
        # explicitly in metadata during corpus construction for this purpose.
        # Hyperparameters map: min_df → prompt__tfidf_min_df (and reference__),
        #                       max_df → prompt__tfidf_max_df (and reference__),
        #                       svd_components → svd__n_components.
        pt = PromptTypes(
            prompt_field              = "utt_text",
            reference_field           = "utt_text",
            output_field              = self._PT_OUTPUT_FIELD,
            n_types                   = self.n_types,
            prompt__tfidf_min_df      = self.min_df,
            reference__tfidf_min_df   = self.min_df,
            prompt__tfidf_max_df      = self.max_df,
            reference__tfidf_max_df   = self.max_df,
            svd__n_components         = self.svd_components,
            verbosity                 = self.verbosity,
        )
        pt.fit(corpus)
        corpus = pt.transform(corpus)
        self._pt_transformer = pt
        return corpus

    def _transform_prompt_types(self, corpus: "Corpus") -> "Corpus":
        corpus = self._pt_transformer.transform(corpus)
        return corpus

    def _fit_and_transform_coordination(self, corpus: "Corpus") -> "Corpus":
        from convokit import Coordination

        logger.info("Coordination: fitting + transforming …")
        # coordination_attribute_name: key written to speaker.meta after transform.
        # target_thresh=3: a target needs at least 3 utterances addressed to them.
        coord = Coordination(
            coordination_attribute_name="coord",
            target_thresh=3,
        )
        coord.fit(corpus)
        corpus = coord.transform(corpus)
        self._coord_transformer = coord
        return corpus

    def _transform_coordination(self, corpus: "Corpus") -> "Corpus":
        # convokit 2.5.x Coordination.transform() requires fit and transform
        # on the SAME corpus object.  For online / RL use (new mini-corpus),
        # we re-fit on the mini-corpus so the constraint is satisfied.
        from convokit import Coordination
        coord = Coordination(coordination_attribute_name="coord", target_thresh=3)
        coord.fit(corpus)
        corpus = coord.transform(corpus)
        return corpus


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3  Per-utterance feature extraction helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _politeness_vec_from_utt(utt: "Utterance") -> np.ndarray:
    """
    Extract the N_POL-dim politeness vector from a transformed utterance.
    Returns zeros if metadata is missing (graceful degradation).
    """
    vec = np.zeros(N_POL, dtype=np.float32)
    meta = utt.meta or {}
    for i, key in enumerate(_POLITENESS_STRATEGY_KEYS):
        val = meta.get(key, 0)
        vec[i] = float(val) if val is not None else 0.0
    return vec


def _build_pt_lookup(corpus: "Corpus", n_types: int, output_field: str) -> Dict[str, np.ndarray]:
    """
    Build a {utt_id: np.ndarray(n_types)} dict from the PromptTypes distance
    vector matrix stored on the corpus.

    convokit 2.5.x stores per-utterance prompt-type distances in a named
    vector matrix (not in utterance metadata directly).  The matrix key is
    "{output_field}__prompt_dists.{n_types}".

    Distance vectors are converted to a soft distribution via softmax(-dists)
    so smaller distance = higher weight for that type.
    """
    lookup: Dict[str, np.ndarray] = {}
    matrix_key = f"{output_field}__prompt_dists.{n_types}"
    try:
        vm = corpus.get_vector_matrix(matrix_key)
        for utt_id in vm.ids:
            raw = vm.get_vectors([utt_id])[0].astype(np.float32)  # (n_types,)
            # softmax(-distances): small distance → large probability
            shifted = -raw - (-raw).max()
            exp_v   = np.exp(shifted)
            lookup[utt_id] = (exp_v / (exp_v.sum() + 1e-8)).astype(np.float32)
    except Exception as e:
        logger.debug("_build_pt_lookup: vector matrix %s not found: %s", matrix_key, e)
    return lookup


def _prompt_type_vec_from_lookup(
    utt_id: str,
    pt_lookup: Dict[str, np.ndarray],
    n_types: int,
) -> np.ndarray:
    """
    Return the n_types-dim prompt-type distribution for an utterance.
    Falls back to uniform when the utterance was not a prompt (no reply).
    """
    vec = pt_lookup.get(utt_id, None)
    if vec is not None and vec.shape[0] == n_types:
        return vec
    return np.full(n_types, 1.0 / n_types, dtype=np.float32)


def _coordination_scores_from_corpus(
    corpus: "Corpus",
    speaker_a: str,
    speaker_b: str,
) -> np.ndarray:
    """
    Return the N_COORD-dim coordination vector:
    "how much does speaker_b accommodate speaker_a's language?"

    This is asymmetric: _coord(a,b) ≠ _coord(b,a).
    Concretely this measures whether, when b replies to a, b mirrors the
    LIWC-style markers (adverb, article, auxverb, conj, ipron, ppron, preps,
    quant) that a used.  Higher scores mean b echoes a's style — a signal
    associated with social deference or alliance-seeking in Diplomacy.

    convokit 2.5.x API: after Coordination.fit_transform(corpus), each speaker
    has speaker.meta["coord"] = {target_id: {marker: float}}.  We read
    speaker_b's coord scores toward speaker_a directly from metadata.

    Returns a zero vector when:
      - the pair had too few exchanges to meet target_thresh
      - the speaker was not seen during fit (new dyad in online RL)
    """
    vec = np.zeros(N_COORD, dtype=np.float32)
    try:
        spk_b = corpus.get_speaker(speaker_b)
        per_marker = spk_b.meta.get("coord", {}).get(speaker_a, None)
        if per_marker is None:
            return vec
        for i, cat in enumerate(_COORD_MARKER_CATS):
            val = per_marker.get(cat, None)
            if val is not None and not np.isnan(float(val)):
                vec[i] = float(val)
    except Exception as e:
        logger.debug(
            "Coordination lookup (%s→%s) failed: %s", speaker_a, speaker_b, e
        )
    return vec


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4  Aggregation:  per-(dyad, phase, direction) feature vectors
# ═══════════════════════════════════════════════════════════════════════════════

# Lookup table type: {(game_id, phase, sender, recipient): np.ndarray (N_V5_PER_OPP,)}
FeatureTable = Dict[Tuple[str, str, str, str], np.ndarray]


def aggregate_per_dyad_phase_direction(
    corpus: "Corpus",
    pipeline: ConvokitPipeline,
    count_norm_cap: float = 20.0,
    avg_len_norm_cap: float = 300.0,
) -> FeatureTable:
    """
    Build a lookup table of v5 feature vectors.

    Key   : (game_id, phase, sender, recipient)
              — "what features describe messages sender→recipient in this phase?"
    Value : np.ndarray of shape (N_V5_PER_OPP,)

    The function separates per-MESSAGE features (politeness, prompt types — these
    are averaged over all messages in the (dyad, phase, direction) bucket) from
    DYAD-LEVEL features (coordination — computed over the full history between
    the two speakers, not per phase).

    Coordination is dyad-level because it requires enough exchanges to be
    meaningful; a single phase rarely provides enough.  The same coordination
    score is therefore shared across all phases for a given (game_id, speaker_a,
    speaker_b) pair.

    count_norm_cap  : message count is divided by this before clamping to [0,1]
    avg_len_norm_cap: average message length (chars) normalised by this cap
    """
    table: FeatureTable = {}

    # ── step 1: build prompt-type lookup from corpus vector matrix ───────────
    # PromptTypes stores distance vectors in a corpus-wide matrix; we build a
    # {utt_id: soft_distribution} dict once so per-utterance lookup is O(1).
    pt_lookup = _build_pt_lookup(
        corpus,
        n_types      = pipeline.n_types,
        output_field = ConvokitPipeline._PT_OUTPUT_FIELD,
    )

    # ── step 2: group utterances by (game_id, phase, sender, recipient) ──────
    bucket_utts: Dict[Tuple[str, str, str, str], List["Utterance"]] = defaultdict(list)
    for utt in corpus.iter_utterances():
        meta      = utt.meta or {}
        game_id   = meta.get("game_id",   "unknown")
        phase     = meta.get("phase",     "unknown")
        sender    = meta.get("sender",    utt.speaker.id)
        recipient = meta.get("recipient", "unknown")
        bucket_utts[(game_id, phase, sender, recipient)].append(utt)

    # ── step 3: pre-compute coordination scores per (speaker_b, speaker_a) ───
    # Coordination is corpus-level; scores come from speaker.meta["coord"]
    # written by Coordination.transform().
    coord_cache: Dict[Tuple[str, str], np.ndarray] = {}

    def _get_coord(speaker_b: str, speaker_a: str) -> np.ndarray:
        key = (speaker_b, speaker_a)
        if key not in coord_cache:
            coord_cache[key] = _coordination_scores_from_corpus(
                corpus, speaker_a=speaker_a, speaker_b=speaker_b,
            )
        return coord_cache[key]

    # ── step 4: build feature vector per bucket ───────────────────────────────
    for (game_id, phase, sender, recipient), utts in bucket_utts.items():
        # Per-message features — average over messages in this bucket
        pol_vecs = np.stack([_politeness_vec_from_utt(u) for u in utts])  # (M, N_POL)
        pt_vecs  = np.stack([
            _prompt_type_vec_from_lookup(u.id, pt_lookup, pipeline.n_types) for u in utts
        ])  # (M, N_PT)

        pol_mean = pol_vecs.mean(axis=0)   # (N_POL,)
        pt_mean  = pt_vecs.mean(axis=0)    # (N_PT,)

        # Dyad-level coordination: "how much does sender accommodate recipient?"
        coord_vec = _get_coord(speaker_b=sender, speaker_a=recipient)  # (N_COORD,)

        # Message statistics
        msg_count    = len(utts)
        avg_len      = np.mean([len(u.text or "") for u in utts])
        count_norm   = min(msg_count   / count_norm_cap,   1.0)
        len_norm     = min(avg_len     / avg_len_norm_cap, 1.0)
        has_message  = 1.0

        stats_vec = np.array([count_norm, len_norm, has_message], dtype=np.float32)

        feat = np.concatenate([pol_mean, pt_mean, coord_vec, stats_vec]).astype(np.float32)
        expected = N_POL + pipeline.n_types + N_COORD + N_STATS
        assert feat.shape[0] == expected, (
            f"Feature dim mismatch: expected {expected}, got {feat.shape[0]}"
        )
        table[(game_id, phase, sender, recipient)] = feat

    logger.info(
        "aggregate_per_dyad_phase_direction: %d buckets built (%d unique games)",
        len(table),
        len({k[0] for k in table}),
    )
    return table


def save_feature_table(table: FeatureTable, path: str) -> None:
    with open(path, "wb") as f:
        pickle.dump(table, f, protocol=4)
    logger.info("Saved feature table (%d entries) to %s", len(table), path)


def load_feature_table(path: str) -> FeatureTable:
    with open(path, "rb") as f:
        table = pickle.load(f)
    logger.info("Loaded feature table (%d entries) from %s", len(table), path)
    return table


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5  v5 feedback tensor:  drop-in replacement for build_language_feedback
# ═══════════════════════════════════════════════════════════════════════════════

def lookup_v5_feedback(
    table: FeatureTable,
    game_id: str,
    phase: str,
    rl_power: str,
) -> "torch.Tensor":
    """
    Build the (7, n_per_opp) feedback tensor from a pre-computed feature table.
    Drop-in replacement for build_language_feedback() in SFT (iter_offline_game).

    Each row i contains features describing messages from POWERS[i] to rl_power.
    Row for rl_power itself is all zeros.

    Returns a (7, n_per_opp) float32 tensor where n_per_opp is inferred from the
    table (= N_POL + pipeline.n_types + N_COORD + N_STATS).
    Flatten to (7*n_per_opp,) before passing to HigherLevelPolicyNet.
    """
    import torch

    # Infer per-opponent dim from the first table entry, fallback to global constant.
    n_per_opp = N_V5_PER_OPP
    if table:
        n_per_opp = next(iter(table.values())).shape[0]

    feedback = torch.zeros(len(POWERS), n_per_opp, dtype=torch.float32)
    for opp in POWERS:
        if opp == rl_power:
            continue
        idx  = POWER_TO_INDEX[opp]
        key  = (game_id, phase, opp, rl_power)
        feat = table.get(key, None)
        if feat is not None:
            feedback[idx] = torch.from_numpy(feat)
    return feedback  # (7, n_per_opp) — flatten to (7*n_per_opp,) for policy net


def build_v5_language_feedback_online(
    rl_power: str,
    game_id: str,
    phase_history: List[Dict],
    current_phase_messages: List[Dict],
    pipeline: ConvokitPipeline,
) -> "torch.Tensor":
    """
    Online path for RL training.  Computes v5 features from messages seen so far
    in the current episode WITHOUT re-fitting.  Uses the pre-fitted pipeline.

    phase_history         : same format as in build_language_feedback() v1
    current_phase_messages: [{sender, recipient, message}] for the current phase

    Returns (7, N_V5_PER_OPP) float32 tensor.

    Performance note: this rebuilds and transforms a mini-corpus on every call.
    In RL episodes that fire μʰⁱ frequently, consider caching the corpus for the
    current episode and only appending the new messages, then calling
    pipeline.transform_only() on the delta.
    """
    import torch

    # Reconstruct a message_history dict from phase_history + current phase
    msg_history: Dict[str, List[Dict]] = defaultdict(list)
    for phase_entry in phase_history:
        ph_name = phase_entry.get("name", "UNKNOWN")
        for m in phase_entry.get("messages", []):
            if isinstance(m, dict) and "sender" in m and "recipient" in m:
                msg_history[ph_name].append(m)
    current_phase_name = "CURRENT"
    for m in current_phase_messages:
        if isinstance(m, dict) and "sender" in m and "recipient" in m:
            msg_history[current_phase_name].append(m)

    # Build mini-corpus
    corpus = build_corpus_from_game_messages(game_id, dict(msg_history))
    if corpus is None:
        return torch.zeros(len(POWERS), N_V5_PER_OPP, dtype=torch.float32)

    # Transform with fitted pipeline (no re-fitting)
    try:
        corpus = pipeline.transform_only(corpus)
    except Exception as exc:
        logger.warning("transform_only failed: %s — returning zeros", exc)
        return torch.zeros(len(POWERS), N_V5_PER_OPP, dtype=torch.float32)

    # Use CURRENT phase for the feedback (most recent signals)
    table = aggregate_per_dyad_phase_direction(corpus, pipeline)

    return lookup_v5_feedback(table, game_id, current_phase_name, rl_power)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6  Integration with SFT cache builder (iter_offline_game patch)
# ═══════════════════════════════════════════════════════════════════════════════

def build_v5_cache_for_all_games(
    game_paths: List[str],
    pipeline_save_path: str,
    table_save_path: str,
    n_types: int = N_PT,
    min_df:  int = 5,
    max_df:  float = 0.8,
) -> Tuple[ConvokitPipeline, FeatureTable]:
    """
    Full offline SFT pre-processing:
      1. Load all games and build a merged corpus.
      2. Fit + transform the pipeline.
      3. Aggregate per-(dyad, phase, direction) features.
      4. Save pipeline and table to disk.

    Returns (pipeline, feature_table) for immediate use.

    Typical SFT usage in run_bots_with_SL_training.py:
        pipeline, table = build_v5_cache_for_all_games(
            game_paths   = glob.glob("pholus/data/games/old_games/*.json"),
            pipeline_save_path = "v5_pipeline.pkl",
            table_save_path    = "v5_feature_table.pkl",
        )
        # then in iter_offline_game():
        #   feedback_t = lookup_v5_feedback(table, game_id, ph, power).view(-1)
        #   ex["feedback"] = feedback_t.detach()
    """
    import json as _json

    games = []
    for path in game_paths:
        try:
            with open(path) as f:
                g = _json.load(f)

            msg_hist = g.get("message_history", {})

            # New-format games store messages inside phases[].messages
            if not msg_hist and g.get("phases"):
                for phase in g["phases"]:
                    ph_name  = phase.get("name", "")
                    ph_msgs  = phase.get("messages") or []
                    if not ph_msgs:
                        continue
                    normalized = []
                    for m in ph_msgs:
                        if not isinstance(m, dict):
                            continue
                        sender    = m.get("sender")    or m.get("from",  "")
                        recipient = m.get("recipient") or m.get("to",    "")
                        message   = m.get("message")   or m.get("body",  "")
                        if sender and recipient:
                            normalized.append({"sender": sender,
                                               "recipient": recipient,
                                               "message": message})
                    if normalized:
                        msg_hist[ph_name] = normalized

            # Use g["id"] for new-format games so lookup_v5_feedback keys match
            game_id = g.get("id") or os.path.basename(path)

            if msg_hist:
                games.append({
                    "game_id":         game_id,
                    "message_history": msg_hist,
                })
        except Exception as exc:
            logger.warning("Skipping %s: %s", path, exc)

    logger.info("Building corpus from %d games …", len(games))
    corpus = build_corpus_from_game_list(games)

    pipeline = ConvokitPipeline(
        n_types = n_types,
        min_df  = min_df,
        max_df  = max_df,
    )
    corpus = pipeline.fit_transform(corpus)
    pipeline.save(pipeline_save_path)

    table = aggregate_per_dyad_phase_direction(corpus, pipeline)
    save_feature_table(table, table_save_path)

    return pipeline, table


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7  Network adapter — update HigherLevelPolicyNet for v5 input dim
# ═══════════════════════════════════════════════════════════════════════════════
#
# For v5 you need to update HigherLevelPolicyNet's input_dim:
#
#   v1 input_dim = 256 (board) + 7 (stances) + 63  (v1 AMR)  = 326
#   v5 input_dim = 256 (board) + 7 (stances) + 273 (v5 lang) = 536
#
# In stance_policy_nets.py, change the default:
#
#   class HigherLevelPolicyNet(nn.Module):
#       def __init__(self, input_dim: int = 536, ...):   # was 326
#
# OR pass input_dim=536 explicitly when calling build_policy_net():
#
#   policy_net = build_policy_net(model_version="v5_convokit",
#                                 input_dim=536, ...)
#
# The weight-transplant logic in run_bots_with_stance_training.py that handles
# 279→326 will need a new branch for 326→536 (or 279→536) if you're loading
# a previously trained v1 checkpoint and fine-tuning on v5 features.
#
# Quick reference:
#   LANG_DIM_V5     = 273   (import from this file)
#   N_V5_PER_OPP    = 39    (import from this file)
#   v5 input_dim    = 256 + 7 + LANG_DIM_V5  =  536   (for hand-crafted board)
#                   = 240 + 7 + LANG_DIM_V5  =  520   (for Cicero board)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 8  Convenience: build "v5" model version string hooks
# ═══════════════════════════════════════════════════════════════════════════════

def needs_v5_feedback(model_version: str) -> bool:
    return model_version == "v5_convokit"


def get_v5_input_dim(board_dim: int = 256) -> int:
    """Return total input_dim for v5: board + stances(7) + AMR(63) + convokit(266)."""
    return board_dim + len(POWERS) + LANG_DIM_V5_COMBINED


def get_v5_no_amr_input_dim(board_dim: int = 256) -> int:
    """Return total input_dim for v5_convokit_no_AMR: board + stances(7) + convokit(266)."""
    return board_dim + len(POWERS) + LANG_DIM_V5


# ═══════════════════════════════════════════════════════════════════════════════
# Quick smoke-test
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Minimal synthetic game to verify the pipeline does not crash
    fake_msg_history = {
        "S1901M": [
            {"sender": "FRANCE",  "recipient": "ENGLAND", "message": "Let's work together this year."},
            {"sender": "ENGLAND", "recipient": "FRANCE",  "message": "I agree, I can support you in the channel."},
            {"sender": "FRANCE",  "recipient": "ENGLAND", "message": "Please hold off attacking my fleets."},
            {"sender": "ENGLAND", "recipient": "FRANCE",  "message": "Of course, I will try to be cautious."},
        ],
        "F1901M": [
            {"sender": "FRANCE",  "recipient": "ENGLAND", "message": "You betrayed me last season!"},
            {"sender": "ENGLAND", "recipient": "FRANCE",  "message": "I had no choice, I'm sorry."},
            {"sender": "GERMANY", "recipient": "FRANCE",  "message": "Shall we form an alliance against England?"},
            {"sender": "FRANCE",  "recipient": "GERMANY", "message": "Yes, let's coordinate our movements."},
        ],
    }

    corpus = build_corpus_from_game_messages("test_game", fake_msg_history)
    print(f"Corpus: {len(list(corpus.iter_utterances()))} utterances, "
          f"{len(list(corpus.iter_conversations()))} conversations")

    pipeline = ConvokitPipeline(n_types=4, min_df=1, max_df=0.99, svd_components=3)
    corpus   = pipeline.fit_transform(corpus)

    table    = aggregate_per_dyad_phase_direction(corpus, pipeline)
    print(f"Feature table: {len(table)} entries")

    import torch
    fb = lookup_v5_feedback(table, "test_game", "S1901M", "FRANCE")
    n_per_opp_test = N_POL + 4 + N_COORD + N_STATS  # n_types=4 in smoke test
    print(f"Feedback tensor shape: {fb.shape}  (expected (7, {n_per_opp_test}) for n_types=4 test)")
    print(f"Flattened dim: {fb.view(-1).shape[0]}  (expected {7 * n_per_opp_test})")
    print(f"Production n_types={N_PT} → N_V5_PER_OPP={N_V5_PER_OPP}, LANG_DIM_V5={LANG_DIM_V5}")
    print(f"v5 policy net input_dim (hand-crafted board, production): {get_v5_input_dim(256)}")

    # ── Dynamic slices for the smoke-test (n_types may differ from N_PT) ────
    nt = pipeline.n_types
    s_pol   = slice(0,              N_POL)
    s_pt    = slice(N_POL,          N_POL + nt)
    s_coord = slice(N_POL + nt,     N_POL + nt + N_COORD)
    s_stats = slice(N_POL + nt + N_COORD, N_POL + nt + N_COORD + N_STATS)

    # ── Print feature table contents ─────────────────────────────────────────
    print("\n── Feature table entries ──")
    for (gid, phase, sender, recipient), feat in sorted(table.items()):
        pol   = feat[s_pol]
        pt    = feat[s_pt]
        coord = feat[s_coord]
        stats = feat[s_stats]
        pol_active = [_POLITENESS_STRATEGY_KEYS[i].split("_")[-1] for i, v in enumerate(pol) if v > 0]
        print(f"  [{phase}] {sender}→{recipient}")
        print(f"    politeness active ({len(pol_active)}): {pol_active if pol_active else 'none'}")
        print(f"    prompt-type dist ({nt} types): {np.round(pt, 3)}")
        print(f"    coordination ({N_COORD} markers): {np.round(coord, 3)}")
        print(f"      markers: {_COORD_MARKER_CATS}")
        print(f"    stats [cnt_norm, avg_len_norm, has_msg]: {np.round(stats, 3)}")

    # ── Print ENGLAND→FRANCE row from FRANCE's perspective ───────────────────
    print("\n── ENGLAND row in FRANCE's feedback (S1901M) ──")
    eng_idx = POWER_TO_INDEX["ENGLAND"]
    eng_row = fb[eng_idx]
    print(f"  row shape : {eng_row.shape}")
    print(f"  politeness: {eng_row[s_pol].numpy()}")
    print(f"  pt dists  : {eng_row[s_pt].numpy()}")
    print(f"  coord     : {eng_row[s_coord].numpy()}")
    print(f"  stats     : {eng_row[s_stats].numpy()}")
    print("\nSmoke-test passed.")
