"""Landmark embeddings — the interface between diagrams and Hilbert space.

A :class:`Configuration` is a fixed set of landmarks. Embedding a diagram
through one turns a multiset of intervals into a vector, and every statistical
claim `akriti.inference` makes is a claim about those vectors, transferred back to
diagram space through the additive interface (Paper III,
``prop:mean-embedding-transfer``).

**The split in this module is between holding a configuration and fitting one.**
Embedding needs ``akriti[numpy]``. :func:`fit_configuration` needs scipy as
well, so it lives behind ``akriti[core]`` and imports it lazily, on RFC-0001
§10.1 requirement 2's terms. A caller handed a fitted configuration — by a
collaborator, or out of a file — can embed with it under ``akriti[numpy]``
alone. Neither extra is the default install, which fetches nothing; this
module imports with neither present, and
``tests/test_core_import_boundary.py`` pins that.

**The numerics are not written here yet.** This module defines the type and the
boundary; the bodies port from the public artifact ``akritihq/place-palace`` at
tag ``v2.0.0-rc1`` (``embedding/nonuniform.py``, ``utils/bottleneck.py``), the
definition-faithful release of 2026-11-13 -- not from the earlier
``stat-papers`` copy (formerly ``PESOSE-27/stat-papers``), which predates the
radius cap, the bottleneck FPS metric and the certificate corrections recorded
in that release's
``CHANGELOG.md`` -- and are human-derived tier under §10 of the development handbook
(``akritihq/handbook``, ``akriti-dev-onboarding.md``, "Use of AI assistance") —
a separate repository, so the reference is named rather than cited as §10.

Papers: PLACE (arXiv:2605.02836), PALACE (arXiv:2605.04046), and Paper III
(arXiv:2609.07691) for what the embedding is required to satisfy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["Configuration", "fit_configuration"]


@dataclass(frozen=True, eq=False)
class Configuration:
    """A fixed landmark configuration, and the provenance of how it was fixed.

    Frozen because every guarantee downstream is stated for a configuration
    held fixed across the inference split. A configuration that can be mutated
    after a diagram has been embedded through it silently invalidates the
    interval computed from those embeddings, and nothing would report it —
    which is I8's argument in RFC-0001 §3.1, reaching this layer unchanged.

    **Frozen stops a field being rebound, and nothing more.** Construction does
    not yet copy the arrays it is given, so the caller's own references alias
    them, and a write such as ``cfg.positions[0, 0] = x`` runs on every backend
    in scope. I8 has the same remainder and requires it stated rather than
    implied: the copy is owed with the port, and the in-place write stays a
    caller contract the type cannot enforce.

    ``eq=False`` because the generated ``__eq__`` and ``__hash__`` would
    compare and hash the array fields as a tuple — ``==`` then raises
    ``ValueError`` and ``hash`` raises ``TypeError``. Equality is identity
    until one is specified. RFC-0001 §6.3 requires exact and approximate
    equality as separate, named methods, and a dataclass default should not
    pick one of them silently.

    Attributes
    ----------
    positions:
        ``(K, 2)`` landmark positions in the diagram frame.
    radii:
        ``(K,)`` landmark radii, positive.
    weights:
        ``(K,)`` configuration weights, with unit sum of squares.
    frame:
        ``L``, the frame size. Diagram coordinates are read relative to it, so
        two configurations with different frames are not comparable and neither
        are results computed under them.
    truncation:
        ``K``, the number of retained coordinates. Carried because RFC-0002
        §2.1 requires a result to say which estimand it refers to: the
        confidence interval is for the separation *in these coordinates*, not
        for an unqualified distance between populations.
    fitted_on:
        How this configuration was obtained. RFC-0002 §2.3 requires an
        implementation to **raise** when a configuration would be fitted on the
        inference sample, and a bare bundle of arrays cannot answer the
        question that rule asks. A content hash of the pilot diagrams is the
        intended spelling — RFC-0001 §8.1's instrument — so that the check is
        mechanical rather than a matter of the caller remembering.
    """

    positions: Any
    radii: Any
    weights: Any
    frame: float
    truncation: int
    fitted_on: str

    def _embed(self, diagram: Any) -> Any:
        """Embed one diagram, returning a ``(K,)`` vector.

        Private, and deliberately. RFC-0001 §4 requires a function consuming
        diagrams to take a leading batch dimension rather than expect a Python
        loop over them, and `CLAUDE.md` notes that a looping public API is very
        hard to withdraw once released. :meth:`embed_batch` is the public entry
        point; this stays only because the upstream has a single-diagram
        function to port. If the port turns out not to need it, deleting a
        private method costs nothing.

        Ports from ``NonUniformEmbedding.embed``.
        """
        raise NotImplementedError(
            "Port from embedding/nonuniform.py: NonUniformEmbedding.embed, "
            "with hard_coords and soft_coords beneath it."
        )

    def embed_batch(self, batch: Any) -> Any:
        """Embed a ``DiagramBatch``, returning ``(n_diagrams, K)``.

        Ports from ``NonUniformEmbedding.embed_dataset``, taking a
        `DiagramBatch` (RFC-0001 §4) rather than a list of arrays: the batch is
        the interchange layer's own container and §4 requires numerical
        functions to take a leading batch dimension rather than loop.
        """
        raise NotImplementedError(
            "Port from embedding/nonuniform.py: NonUniformEmbedding.embed_dataset."
        )


def fit_configuration(
    pilot: Any,
    *,
    truncation: int,
    frame: float,
    tau: float | None = None,
    seed: int | None = None,
) -> Configuration:
    """Fit a configuration on a **pilot** split. Requires ``akriti[core]``.

    Ports from ``init_nonuniform_from_data``, whose class-aware farthest-point
    sampling is the one part of this module needing scipy.

    The argument is named ``pilot`` rather than ``diagrams`` deliberately.
    RFC-0002 §2.2 makes the pilot/inference split the default protocol, and
    §2.3 prohibits fitting on the inference sample outright — the parameter
    name is the first place a caller can be told which half this takes.
    """
    raise NotImplementedError(
        "Port from embedding/nonuniform.py: init_nonuniform_from_data, with "
        "farthest_point_sampling beneath it. scipy is imported lazily inside "
        "the body, never at module scope (RFC-0001 §10.1 requirement 2)."
    )
