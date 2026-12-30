"""Config mistakes give one plain message naming the setting (and line), not a traceback later."""
import copy

import pytest
import yaml

from ceapp import readiness
from ceapp.config import (ConfigError, load_config, reference_config, unknown_settings,
                          validate_config)


def _write(tmp_path, cfg_or_text, name="config.yaml"):
    p = tmp_path / name
    p.write_text(cfg_or_text if isinstance(cfg_or_text, str) else yaml.safe_dump(cfg_or_text), encoding="utf-8")
    return p


def test_shipped_config_is_valid_and_has_no_unknown_names():
    cfg = reference_config()
    assert validate_config(cfg) == []
    assert unknown_settings(cfg) == []


def test_yaml_syntax_error_names_line_and_column(tmp_path):
    p = _write(tmp_path, "source:\n  input: 0\n  label: \"Class\n model:\n")
    with pytest.raises(ConfigError) as e:
        load_config(str(p))
    msg = str(e.value)
    assert "config.yaml line" in msg and "column" in msg and "indentation" in msg
    assert "Traceback" not in msg


def test_tab_indent_is_explained(tmp_path):
    p = _write(tmp_path, "source:\n\tinput: 0\n")
    with pytest.raises(ConfigError, match="line 2: a Tab character"):
        load_config(str(p))


def test_empty_and_non_mapping_files(tmp_path):
    with pytest.raises(ConfigError, match="is empty"):
        load_config(str(_write(tmp_path, "")))
    with pytest.raises(ConfigError, match="not a single list"):
        load_config(str(_write(tmp_path, "- a\n- b\n")))


def test_missing_section_and_setting_are_named(tmp_path):
    cfg = reference_config()
    del cfg["storage"]
    del cfg["features"]["keypoint_conf"]
    with pytest.raises(ConfigError) as e:
        load_config(str(_write(tmp_path, cfg)))
    msg = str(e.value)
    assert "required section 'storage' is missing" in msg
    assert "required setting 'features.keypoint_conf' is missing (shipped value: 0.4)" in msg


def test_wrong_kind_of_value():
    cfg = reference_config()
    cfg["features"]["head_up_ratio"] = "high"
    cfg["privacy"]["block_network"] = "yes"
    p = validate_config(cfg)
    assert "features.head_up_ratio must be a number (got 'high')" in p
    assert "privacy.block_network must be true or false (got 'yes')" in p


def test_one_message_per_setting_specific_wording_wins():
    cfg = reference_config()
    cfg["privacy"]["min_group_size"] = "5"
    p = validate_config(cfg)
    assert len([m for m in p if m.startswith("privacy.min_group_size")]) == 1
    assert "integer >= 2" in p[0]


def test_typos_are_warned_with_suggestion():
    cfg = reference_config()
    cfg["privacy"]["min_group_sise"] = 3
    cfg["privcy"] = {}
    cfg["totally_new"] = 1
    w = unknown_settings(cfg)
    assert "unknown setting 'privacy.min_group_sise' is ignored. Did you mean 'privacy.min_group_size'?" in w
    assert any("'privcy'" in m and "'privacy'" in m for m in w)
    assert "unknown setting 'totally_new' is ignored." in w


def test_readiness_warns_on_typo_but_still_starts(tmp_path):
    cfg = reference_config()
    cfg["model"]["backend"] = "synthetic"
    cfg["storage"]["database"] = str(tmp_path / "d.db")
    cfg["source"]["proces_fps"] = 4
    p = _write(tmp_path, cfg)
    checks, loaded = readiness.run_checks(str(p))
    names = {c.name: c for c in checks}
    assert loaded is not None
    assert names["Config names"].status == "WARN" and "source.process_fps" in names["Config names"].detail
    assert readiness.ready(checks)


def test_readiness_reports_yaml_error_as_one_fail_line(tmp_path):
    p = _write(tmp_path, "model:\n  backend: [synthetic\n")
    checks, cfg = readiness.run_checks(str(p))
    assert cfg is None
    bad = [c for c in checks if c.name == "Config"][0]
    assert bad.status == "FAIL" and "line" in bad.detail


def test_overrides_are_not_reported_as_unknown():
    # programmatic overrides (simulator, tests) may add internal keys; only the file is checked
    cfg = load_config(overrides={"teacher": {"events": [[1.0, "question"]]}})
    assert cfg["teacher"]["events"]
    assert validate_config(copy.deepcopy(cfg)) == []
