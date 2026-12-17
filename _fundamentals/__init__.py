"""flexdata fundamentals subsystem (v1, EODHD provider).

Local-first, cached point-in-time (PIT) fundamental data and derived ratios.
See ``docs/specs/fundamentals_v1_spec.md`` for the design and the PIT contract.

This package is built out task-by-task; ``__init__`` deliberately imports
nothing so that a partially-implemented tree still imports cleanly. Import the
concrete modules directly (e.g. ``from photondata._fundamentals import fields``).
"""
