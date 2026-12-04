"""Fast highlight extent and Deep review_state are closed enums: unknown values fail typed."""

from __future__ import annotations

import copy
import json

import httpx
import pytest
from pydantic import JsonValue

from synth_ai.errors import ResponseContractError
from synth_ai.index import (
    IndexFastMatched,
    IndexHighlight,
    IndexHighlightExtent,
    IndexSearchStatusReviewState,
)
from tests.test_index import SEARCH_ID, golden, index
from tests.test_index_surfaces import env, run_cli  # noqa: F401  (pytest fixture)


def _fast_with_extent(extent: JsonValue | None) -> dict[str, JsonValue]:
    _, body = golden("fast_matched")
    body = copy.deepcopy(body)
    result = body["result"]
    assert isinstance(result, dict)
    hits = result["hits"]
    assert isinstance(hits, list) and isinstance(hits[0], dict)
    highlights = hits[0]["highlights"]
    assert isinstance(highlights, list) and isinstance(highlights[0], dict)
    highlight = highlights[0]
    if extent is None:
        del highlight["extent"]
    else:
        highlight["extent"] = extent
    return body


def test_extent_and_review_state_are_the_contract_enums():
    assert [e.value for e in IndexHighlightExtent] == ["whole_chunk", "window", "unrecorded"]
    assert {s.value for s in IndexSearchStatusReviewState} == {
        "not_required",
        "review_pending",
        "available",
        "withheld",
        "review_unavailable",
    }


@pytest.mark.parametrize("extent", list(IndexHighlightExtent))
async def test_fast_highlight_decodes_each_extent(extent):
    body = _fast_with_extent(extent.value)
    keyed = await index(lambda request: httpx.Response(200, json=body)).search("hello")
    result = keyed.value.result
    assert isinstance(result, IndexFastMatched)
    highlight = result.hits[0].highlights[0]
    assert isinstance(highlight, IndexHighlight)
    assert highlight.extent is extent


@pytest.mark.parametrize("extent", ["sentence", "", 3, None])
async def test_unknown_or_missing_extent_is_a_contract_error(extent):
    body = _fast_with_extent(extent)
    client = index(lambda request: httpx.Response(200, json=body))
    with pytest.raises(ResponseContractError):
        await client.search("hello")


async def test_unknown_review_state_is_a_contract_error():
    _, body = golden("deep_answered")
    body = {**body, "review_state": "reviewing"}
    client = index(lambda request: httpx.Response(200, json=body))
    with pytest.raises(ResponseContractError):
        await client.result(SEARCH_ID)


async def test_unknown_status_review_state_is_a_contract_error():
    _, body = golden("deep_status_queued")
    body = {**body, "review_state": "reviewing"}
    client = index(lambda request: httpx.Response(200, json=body))
    with pytest.raises(ResponseContractError):
        await client.get(SEARCH_ID)


def test_cli_prints_highlight_extent_and_review_state(env, capsys):  # noqa: F811
    body = _fast_with_extent("window")
    code, out, err = run_cli(
        capsys, lambda request: httpx.Response(200, json=body), "index", "search", "hi", "--json"
    )
    assert code == 0, err
    printed = json.loads(out)["value"]
    assert printed["review_state"] == "not_required"
    assert printed["result"]["hits"][0]["highlights"][0]["extent"] == "window"


def test_cli_unknown_extent_is_a_refusal_not_output(env, capsys):  # noqa: F811
    body = _fast_with_extent("sentence")
    code, out, err = run_cli(
        capsys, lambda request: httpx.Response(200, json=body), "index", "search", "hi", "--json"
    )
    assert code != 0 and out == ""
    assert "response_contract_invalid" in err
