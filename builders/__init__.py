"""Offline builders of the planner's assets. Each folder builds one asset from its inputs; the planner reads only the
outputs, under cutamp/robots/assets/ and models/, and never imports this package. Run each from the repository root
with ``python -m builders.<folder>.<module>``; README.md lists when to rebuild what."""
