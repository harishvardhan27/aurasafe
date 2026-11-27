import json

import pytest

from gateway_service.region_policy import DEFAULT_POLICIES, RegionPolicy


def test_below_threshold_is_safe_and_at_threshold_is_blocked():
    policy = RegionPolicy()
    t = DEFAULT_POLICIES["US"]["image"]
    assert policy.is_content_safe(t - 0.001, "US", "image")
    assert not policy.is_content_safe(t, "US", "image")


def test_unknown_region_falls_back_to_default():
    policy = RegionPolicy()
    assert policy.resolve_region("MARS") == "DEFAULT"
    assert policy.threshold("mars", "text") == DEFAULT_POLICIES["DEFAULT"]["text"]


def test_region_is_case_insensitive():
    assert RegionPolicy().threshold("eu", "video") == DEFAULT_POLICIES["EU"]["video"]


def test_json_file_overrides_defaults(tmp_path):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"regions": {"US": {"image": 0.42}, "LATAM": {"image": 0.5, "video": 0.5,
                                                                              "text": 0.5}}}))
    policy = RegionPolicy(str(path))
    assert policy.threshold("US", "image") == 0.42
    assert policy.threshold("US", "text") == DEFAULT_POLICIES["US"]["text"]  # untouched keys kept
    assert "LATAM" in policy.regions()


@pytest.mark.parametrize("bad", [0, 1.5, None])
def test_invalid_thresholds_rejected(bad):
    with pytest.raises(ValueError):
        RegionPolicy(policies={"DEFAULT": {"image": bad, "video": 0.5, "text": 0.5}})


def test_missing_default_rejected():
    with pytest.raises(ValueError):
        RegionPolicy(policies={"US": {"image": 0.5, "video": 0.5, "text": 0.5}})
