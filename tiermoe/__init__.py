"""TierMoE-EXL3: Three-tier (VRAM / Pure-Pinned Exclusive L2 / O_DIRECT NVMe) MoE inference engine for EXL3 models."""

from .engine import V5EngineConfig as TierMoEConfig
from .engine import V5LowRamMoEEngine as TierMoEEngine
from .expert_index import EXL3ExpertIndex, ExpertMeta, ExpertTensorSlice
from .lowram_store import EXL3V5LowRamStore as DirectPinnedStore
from .pinned_l2_index import EXL3PinnedL2Index, ExpertPackLayout

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "TierMoEEngine",
    "TierMoEConfig",
    "DirectPinnedStore",
    "EXL3ExpertIndex",
    "EXL3PinnedL2Index",
    "ExpertMeta",
    "ExpertTensorSlice",
    "ExpertPackLayout",
]
