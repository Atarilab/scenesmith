"""Material properties utilities.

Loads material properties from materials.yaml and provides accessor functions.
"""

import logging

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

console_logger = logging.getLogger(__name__)

# Default friction for unknown materials.
DEFAULT_FRICTION = 0.5
DEFAULT_RESTITUTION = 0.05
DEFAULT_TORSIONAL_FRICTION = 0.005
DEFAULT_ROLLING_FRICTION = 0.0002

# Path to materials data file.
MATERIALS_YAML_PATH = Path(__file__).parent / "data" / "materials.yaml"


@dataclass(frozen=True)
class ContactMaterialProperties:
    """Simulator contact physics properties for a surface material."""

    name: str
    friction: float = DEFAULT_FRICTION
    static_friction: float = DEFAULT_FRICTION
    dynamic_friction: float = DEFAULT_FRICTION
    restitution: float = DEFAULT_RESTITUTION
    torsional_friction: float = DEFAULT_TORSIONAL_FRICTION
    rolling_friction: float = DEFAULT_ROLLING_FRICTION
    density: float = 1000.0


# Keyword heuristics to infer a physical material name from AmbientCG folder IDs
# or asset descriptions (e.g., "Concrete049" -> "concrete", "Planks040" -> "wood_floor").
_MATERIAL_NAME_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("concrete", "concrete"),
    ("asphalt", "concrete"),
    ("paving", "stone"),
    ("brick", "stone"),
    ("stone", "stone"),
    ("marble", "stone"),
    ("granite", "stone"),
    ("tile", "tile"),
    ("terrazzo", "tile"),
    ("plaster", "plaster"),
    ("drywall", "plaster"),
    ("stucco", "plaster"),
    ("wallpaper", "paper"),
    ("carpet", "carpet"),
    ("rug", "carpet"),
    ("fabric", "fabric"),
    ("cloth", "fabric"),
    ("woodfloor", "wood_floor"),
    ("wood_floor", "wood_floor"),
    ("planks", "wood_floor"),
    ("parquet", "wood_floor"),
    ("wood", "wood"),
    ("bark", "wood"),
    ("steel", "steel"),
    ("aluminum", "aluminum"),
    ("aluminium", "aluminum"),
    ("metal", "metal"),
    ("iron", "steel"),
    ("glass", "glass"),
    ("ceramic", "ceramic"),
    ("porcelain", "ceramic"),
    ("cardboard", "cardboard"),
    ("carton", "cardboard"),
    ("corrugated", "cardboard"),
    ("leather", "leather"),
    ("rubber", "rubber"),
    ("silicone", "silicone"),
    ("plastic", "plastic"),
    ("tote", "hdpe_plastic"),
    ("foam", "foam"),
    ("cork", "cork"),
    ("clay", "clay"),
    ("paper", "paper"),
)


def infer_material_from_name(name: str, default: str = "wood") -> str:
    """Infer a canonical materials.yaml key from a material ID or object name."""
    lower = name.lower()
    materials = load_materials()
    if lower in materials:
        return lower
    for keyword, canonical in _MATERIAL_NAME_KEYWORDS:
        if keyword in lower:
            return canonical
    return default


def get_contact_properties(material: str) -> ContactMaterialProperties:
    """Get full contact physics properties for a material (case-insensitive)."""
    materials = load_materials()
    material_lower = material.lower().strip()
    entry = materials.get(material_lower)
    if entry is None:
        inferred = infer_material_from_name(material_lower, default="")
        if inferred and inferred in materials:
            entry = materials[inferred]
            material_lower = inferred

    if entry is None:
        console_logger.debug(
            f"Unknown material '{material}', using default contact properties"
        )
        return ContactMaterialProperties(name=material_lower or "default")

    friction = float(entry.get("friction", DEFAULT_FRICTION))
    static_friction = float(entry.get("static_friction", friction))
    dynamic_friction = float(entry.get("dynamic_friction", friction))
    return ContactMaterialProperties(
        name=material_lower,
        friction=friction,
        static_friction=static_friction,
        dynamic_friction=dynamic_friction,
        restitution=float(entry.get("restitution", DEFAULT_RESTITUTION)),
        torsional_friction=float(
            entry.get("torsional_friction", DEFAULT_TORSIONAL_FRICTION)
        ),
        rolling_friction=float(
            entry.get("rolling_friction", DEFAULT_ROLLING_FRICTION)
        ),
        density=float(entry.get("density", 1000.0)),
    )


@lru_cache(maxsize=1)
def load_materials() -> dict[str, dict]:
    """Load material properties from materials.yaml.

    Returns:
        Dictionary mapping material names to their properties.
        Each material has: youngs_modulus, density, friction, material_modulus.
    """
    if not MATERIALS_YAML_PATH.exists():
        console_logger.warning(
            f"Materials file not found at {MATERIALS_YAML_PATH}, "
            f"using default friction={DEFAULT_FRICTION}"
        )
        return {}

    with open(MATERIALS_YAML_PATH) as f:
        return yaml.safe_load(f)


def get_friction(material: str) -> float:
    """Get friction coefficient for a material.

    Args:
        material: Material name (case-insensitive).

    Returns:
        Friction coefficient. Returns DEFAULT_FRICTION if material not found.
    """
    materials = load_materials()
    material_lower = material.lower()

    if material_lower in materials:
        return materials[material_lower].get("friction", DEFAULT_FRICTION)

    console_logger.debug(
        f"Unknown material '{material}', using default friction={DEFAULT_FRICTION}"
    )
    return DEFAULT_FRICTION


def get_density(material: str) -> float:
    """Get density for a material in kg/m^3.

    Args:
        material: Material name (case-insensitive).

    Returns:
        Density in kg/m^3. Returns 1000.0 (water density) if material not found.
    """
    materials = load_materials()
    material_lower = material.lower()

    default_density = 1000.0
    if material_lower in materials:
        return materials[material_lower].get("density", default_density)

    console_logger.debug(
        f"Unknown material '{material}', using default density={default_density}"
    )
    return default_density
