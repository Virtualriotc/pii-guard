"""PII Guard for Claude Code — local, fail-closed masking proxy.

Foundation package: shared contract (`contract`), config (`config`),
endpoint policy (`endpoints`), safe body I/O (`bodyio`), and the fail-closed
transport proxy (`proxy`). Engine / masker / hooks / audit / images are later
workstreams and are NOT part of this foundation.
"""

__all__ = [
    "contract",
    "config",
    "endpoints",
    "bodyio",
    "proxy",
    "blockmsg",
    "cli",
]
