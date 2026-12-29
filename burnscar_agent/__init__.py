"""Agentic wildfire burn-scar segmentation with spectral verification."""
from .agent import AgentConfig, BurnScarAgent
from .baselines import oracle_best, oracle_keep, single_pass, tool_only
from .metrics import Meter, paired_bootstrap, score, tile_iou
from .spectral import TrainStats, nbr, ndvi
from .tools import Proposer
from .vlm import VLM, BudgetExceeded, CacheMiss, cache_only_backend, gemini_backend

__all__ = ["AgentConfig", "BurnScarAgent", "single_pass", "tool_only", "oracle_keep", "oracle_best", "Meter", "score",
           "tile_iou", "paired_bootstrap", "TrainStats", "nbr", "ndvi", "Proposer", "VLM", "BudgetExceeded",
           "CacheMiss", "cache_only_backend", "gemini_backend"]
