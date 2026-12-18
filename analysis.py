"""Run AeroAnalysisToolkit with the original TALON example defaults."""

from pathlib import Path

from source.cli import main


if __name__ == "__main__":
    raise SystemExit(main(default_config=Path(__file__).with_name("examples") / "talon.json"))
