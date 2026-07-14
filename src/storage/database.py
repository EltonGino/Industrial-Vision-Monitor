from __future__ import annotations


def get_database_url() -> str:
    """Return the reserved local database URL.

    The implemented MVP deliberately uses :class:`LocalResultsRepository` and
    run-scoped JSON artifacts, so no database connection is opened. Keeping the
    URL in one place makes a later indexed-history layer additive rather than a
    breaking storage migration.
    """

    return "sqlite:///data/processed/industrial_vision_monitor.db"
