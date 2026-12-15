import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.audio import load_audio
from src.diagnostics.ctc_context import frame_centers, greedy_runs, validate_decode
from src.models.phoneticxeus import MODEL_REVISION, PhoneticXEUSRecognizer


@pytest.mark.integration
@pytest.mark.skipif(
  os.environ.get("ACOUSTICXEUS_RUN_INTEGRATION") != "1",
  reason="set ACOUSTICXEUS_RUN_INTEGRATION=1 to download the 2.3 GB model",
)
def test_real_model_is_pinned_deterministic_and_exposes_logits(
  tmp_path: Path,
) -> None:
  import torch

  recognizer = PhoneticXEUSRecognizer.load(device="cpu")
  audio_path = tmp_path / "local.wav"
  sf.write(audio_path, np.zeros(16_000, dtype=np.float32), 16_000, subtype="FLOAT")
  waveform = load_audio(audio_path).samples
  first = recognizer.transcribe(waveform)
  second = recognizer.transcribe(waveform)
  assert first == second
  assert recognizer.metadata.revision == MODEL_REVISION
  wrapper_logits = recognizer.frame_logits(waveform)
  assert wrapper_logits.shape[1] == len(recognizer.vocabulary)
  with torch.inference_mode():
    upstream = recognizer._model.transcribe(torch.from_numpy(waveform))[0]
    upstream_logits = (
      recognizer._model(input_values=torch.from_numpy(waveform).unsqueeze(0))
      .logits[0]
      .numpy()
    )
  assert first.raw_phones == upstream["predicted_transcript"]
  assert first.processed_ipa == upstream["processed_transcript"]
  np.testing.assert_array_equal(wrapper_logits, upstream_logits)
  representations, hooked_logits, metadata = recognizer.extract_representations(
    waveform, layers=("interctc:4", "interctc:8", "interctc:12", "final")
  )
  np.testing.assert_array_equal(hooked_logits, wrapper_logits)
  assert set(representations) == {"interctc:4", "interctc:8", "interctc:12", "final"}
  assert metadata["one_based_encoder_indexing"] is True
  assert metadata["interctc_conditioning_preserved"] is True
  spec = recognizer.ctc_diagnostic_spec()
  assert spec["blank_id"] == recognizer._model.model.get_blank_id()
  branches, validated = recognizer.diagnostic_ctc_logits(
    waveform, validate_transcription=True
  )
  np.testing.assert_array_equal(branches["final"], wrapper_logits)
  assert set(branches) == {"4", "8", "12", "final"}
  centers = frame_centers(len(wrapper_logits), len(waveform), spec)
  runs = greedy_runs(
    np.argmax(wrapper_logits, axis=1),
    centers,
    recognizer.vocabulary,
    spec["blank_id"],
    spec["stride_samples"] / 16000,
    1,
  )
  validate_decode(runs, validated)
  controlled, _ = recognizer.diagnostic_ctc_logits(
    waveform, target_normalization_samples=waveform
  )
  np.testing.assert_allclose(controlled["final"], wrapper_logits, atol=1e-4, rtol=1e-4)


@pytest.mark.cuda
@pytest.mark.skipif(
  os.environ.get("ACOUSTICXEUS_RUN_CUDA") != "1",
  reason="set ACOUSTICXEUS_RUN_CUDA=1 on a CUDA host",
)
def test_cuda_smoke() -> None:
  pytest.importorskip("torch")
  recognizer = PhoneticXEUSRecognizer.load(device="cuda")
  recognizer.transcribe(np.zeros(16_000, dtype=np.float32))
