"""Thematic labels used during dataset quality review."""

from __future__ import annotations

from collections.abc import Iterable

THEME_DEFINITIONS: list[tuple[str, tuple[str, ...]]] = [
    (
        "галактики и туманности",
        ("galaxy", "galaxies", "nebula", "nebulae", "andromeda", "orion nebula", " milky way"),
    ),
    (
        "планеты и спутники",
        (
            "planet",
            "moon",
            "satellite of",
            "jupiter",
            "saturn",
            "mars",
            "earth",
            "venus",
            "neptune",
            "uranus",
            "pluto",
            "lunar",
        ),
    ),
    (
        "звёзды и другие небесные тела",
        (
            "star cluster",
            "star ",
            "stars",
            "supernova remnant",
            "black hole",
            "pulsar",
            "quasar",
            "asteroid",
            "comet",
            "dwarf",
        ),
    ),
    (
        "астрономические явления",
        (
            "eclipse",
            "transit",
            "aurora",
            "meteor",
            "conjunction",
            "occultation",
            "solar flare",
            "cme",
        ),
    ),
    (
        "изображения наблюдений и научные визуализации",
        (
            "spectrum",
            "spectroscop",
            "chart",
            "plot",
            "visualization",
            "false color",
            "false-colour",
            "composite",
        ),
    ),
    (
        "телескопы и оборудование",
        (
            "telescope",
            "instrument",
            "mirror",
            "detector",
            "camera",
            "spectrograph",
            "jwst",
            "hubble space telescope hardware",
        ),
    ),
    ("обсерватории", ("observatory", "paranal", "mauna kea", "la silla", "cerro")),
    (
        "люди и мероприятия",
        ("astronaut", "scientist", "engineer", "conference", "team", "portrait", "crew"),
    ),
    (
        "художественные и иллюстративные материалы",
        ("artist", "illustration", "artwork", "concept", "infographic", "animation"),
    ),
    ("космические объекты", ("space", "cosmos", "universe", "deep field", "cluster of galaxies")),
    ("прочие изображения", ()),
]


def theme_labels() -> list[str]:
    return [name for name, _ in THEME_DEFINITIONS]


def classify_theme(
    *,
    title: str = "",
    description: str = "",
    keywords: Iterable[str] | None = None,
    source_category: str = "",
) -> str:
    blob = " ".join(
        part.lower()
        for part in (title, description, source_category, " ".join(keywords or []))
        if part
    )
    for name, needles in THEME_DEFINITIONS:
        if name == "прочие изображения":
            continue
        if any(needle.strip() and needle in blob for needle in needles):
            return name
    return "прочие изображения"
