"""Model pipelines, explanations and the deployable detector artifact."""

from phishguard.models.detector import ArtifactIntegrityError, ModelCard, PhishingDetector
from phishguard.models.pipelines import PrefitSoftVoting, assemble, build_model
from phishguard.models.specs import ModelSpecs

__all__ = [
    "ArtifactIntegrityError",
    "ModelCard",
    "ModelSpecs",
    "PhishingDetector",
    "PrefitSoftVoting",
    "assemble",
    "build_model",
]
