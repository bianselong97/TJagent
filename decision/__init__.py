"""Huheng (沪衡) Cross-Facility Maintenance Window Decision System.

Core package providing:
- Spatial road-network detour and conflict detection (OSM GeoJSON)
- BPR traffic delay estimation and Open-Meteo weather integration
- Exact branch-and-bound multi-visit maintenance window optimization
- Dynamic replanning (constraints, sensor updates, construction feedback)
- Independent rule validation, causal explanations, and decision analysis
- CLI and FastAPI / HTTP REST interfaces
"""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
DEFAULT_SHARED_DIR = PROJECT_ROOT / "shared"

__all__ = ["PACKAGE_DIR", "PROJECT_ROOT", "DEFAULT_SHARED_DIR"]
