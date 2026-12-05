"""The envelope a policy is trained on, which bounds what the planner may send it.

One YAML file per trained policy, pinned under ``assets/envelopes/``. The planner enforces the joint ranges
(``cutamp/robots/curobo.py`` cuts the limits).
"""

from pathlib import Path
from typing import Dict, NamedTuple, Tuple

import yaml

ENVELOPES_DIR = Path(__file__).parent / "assets" / "envelopes"


class Envelope(NamedTuple):
    name: str
    joint_ranges: Dict[str, Tuple[float, float]]  # cuts inside the soft limits; unlisted joints keep them


def load_envelope(name: str) -> Envelope:
    """The envelope pinned as ``assets/envelopes/<name>.yml``. Raises unless the file names itself ``name`` and holds
    exactly the Envelope's fields."""
    path = ENVELOPES_DIR / f"{name}.yml"
    fields = yaml.safe_load(path.read_text())
    if fields.get("name") != name:
        raise ValueError(f"{path} names itself {fields.get('name')!r}, not {name!r}")
    fields["joint_ranges"] = {joint: (float(lo), float(hi)) for joint, (lo, hi) in fields["joint_ranges"].items()}
    return Envelope(**fields)
