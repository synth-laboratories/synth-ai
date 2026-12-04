"""Index limits on a launch: SYN-5492."""

import pytest
from pydantic import ValidationError

from synth_ai.models import OwnerResourceRequest

REQUEST = {
    "plugin": "index",
    "roles": ["planner", "worker"],
    "limits": {"spend_micros": 0, "index_searches": 20, "calls": 60},
    "selection": {},
}


def test_index_limits_keep_their_wire_shape():
    resource = OwnerResourceRequest.model_validate(REQUEST)
    assert resource.model_dump(mode="json", exclude_unset=True) == REQUEST


def test_index_opt_out_is_expressible():
    limits = {"spend_micros": 0, "index_searches": 0}
    resource = OwnerResourceRequest.model_validate({**REQUEST, "limits": limits})
    assert resource.limits["index_searches"] == 0


@pytest.mark.parametrize("change", [{"plugin": "forge"}, {"collections": ["private"]}])
def test_unknown_plugins_and_fields_are_refused(change):
    with pytest.raises(ValidationError):
        OwnerResourceRequest.model_validate({**REQUEST, **change})


def test_index_deep_opt_in_keeps_its_wire_shape():
    limits = {
        "spend_micros": 1_000_000,
        "index_searches": 4,
        "calls": 20,
        "deep_max_charge_micros": 500_000,
    }
    resource = OwnerResourceRequest.model_validate({**REQUEST, "limits": limits})
    assert resource.model_dump(mode="json", exclude_unset=True)["limits"] == limits
