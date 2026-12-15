"""Minimal, lossless-by-policy audio input utilities."""

from .loading import AudioData, AudioError, load_audio

__all__ = ["AudioData", "AudioError", "load_audio"]
