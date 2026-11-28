"""Run-directory layout of the sweep runner (no training is run)."""

from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

from scripts.run_sweep import _build_config, _run_dir, robustness_overrides

CONFIG = Path(__file__).resolve().parent.parent / "configs" / "experiment" / "robustness_check.yaml"


def test_robustness_cells_get_distinct_run_dirs() -> None:
    """Every (check, data, network, seed) run has its own directory."""
    cfg = OmegaConf.to_container(OmegaConf.load(CONFIG), resolve=True)
    dirs = []
    for check_name, check_cfg in cfg["checks"].items():
        for data_level in check_cfg["data_levels"]:
            for network_level in check_cfg["network_levels"]:
                for run_seed in cfg["run_seeds"]:
                    for graph_seed in cfg["graph_seeds"]:
                        run_cfg = _build_config(robustness_overrides(
                            cfg, check_name, data_level, network_level,
                            run_seed, graph_seed,
                        ))
                        run_dir = _run_dir(run_cfg)
                        assert f"robustness_{check_name}" in run_dir.parts
                        dirs.append(run_dir)
    assert len(dirs) == len(set(dirs))


def test_robustness_check_has_enough_seeds() -> None:
    """The paired interaction test needs at least 3 run seeds (CLAUDE.md)."""
    cfg = OmegaConf.load(CONFIG)
    assert len(cfg.run_seeds) >= 3
