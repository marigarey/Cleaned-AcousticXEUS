from pathlib import Path

from src.artifacts import atomic_write_json
from src.workflow import run_workflow


def test_atomic_result_publication(tmp_path: Path) -> None:
  destination = tmp_path / "nested" / "result.json"
  atomic_write_json(destination, {"complete": True})
  assert destination.read_text() == '{\n  "complete": true\n}\n'
  assert not list(destination.parent.glob("*.tmp"))


def test_workflow_resume(tmp_path: Path) -> None:
  output = tmp_path / "out"
  config = tmp_path / "workflow.toml"
  config.write_text(
    f'''[variables]\noutput_root = "{output}"\n\n'''
    """[stages.one]\n"""
    """command = ["-c", "from pathlib import Path; """
    """Path(r'{output_root}/done').write_text('ok')"]\n"""
    """outputs = ["{output_root}/done"]\n"""
  )
  first = run_workflow(config)
  second = run_workflow(config, resume=True)
  assert first["stages"][0]["status"] == "completed"
  assert second["stages"][0]["status"] == "resumed"
