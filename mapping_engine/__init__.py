"""Extensible, model-independent posture mapping and repetition evaluation."""
from .engine import MappingEngine
from .specs import load_spec, list_exercises
__all__ = ["MappingEngine", "load_spec", "list_exercises"]
