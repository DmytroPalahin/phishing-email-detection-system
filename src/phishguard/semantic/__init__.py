"""Semantic analysis: latent semantic embeddings, similarity search, campaign discovery."""

from phishguard.semantic.campaigns import Campaign, discover_campaigns
from phishguard.semantic.encoders import LsaEncoder, TextEncoder
from phishguard.semantic.index import SemanticIndex

__all__ = ["Campaign", "LsaEncoder", "SemanticIndex", "TextEncoder", "discover_campaigns"]
