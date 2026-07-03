"""
Engineering calculation tools for the agent to call.

Each function here is deliberately simple and deterministic — the point of
tool-calling is that the LLM never does the arithmetic itself. It picks
the right function and the right inputs; Python does the math. This is
the core reliability argument for tool use: LLMs are unreliable at
multi-digit arithmetic and unit tracking, but perfectly reliable at
picking "use FOS calculator with these three numbers" from a sentence.
"""

import pint

ureg = pint.UnitRegistry()

# --- Small material property database ------------------------------------
# Yield strength and density for common engineering materials.
# Extend this dict to add more materials.
MATERIALS = {
    "al 7075-t6": {"yield_strength_mpa": 503, "density_kg_m3": 2810, "elastic_modulus_gpa": 71.7},
    "al 6061-t6": {"yield_strength_mpa": 276, "density_kg_m3": 2700, "elastic_modulus_gpa": 68.9},
    "mild steel": {"yield_strength_mpa": 250, "density_kg_m3": 7850, "elastic_modulus_gpa": 200},
    "en24 steel": {"yield_strength_mpa": 680, "density_kg_m3": 7850, "elastic_modulus_gpa": 205},
    "titanium ti-6al-4v": {"yield_strength_mpa": 880, "density_kg_m3": 4430, "elastic_modulus_gpa": 113.8},
    "stainless steel 304": {"yield_strength_mpa": 215, "density_kg_m3": 8000, "elastic_modulus_gpa": 193},
}


def calculate_fos(load_n: float, cross_section_area_mm2: float, yield_strength_mpa: float) -> dict:
    """
    Factor of Safety = yield strength / applied stress.
    Applied stress (MPa) = load (N) / area (mm^2), since 1 MPa = 1 N/mm^2.
    """
    if cross_section_area_mm2 <= 0:
        return {"error": "cross_section_area_mm2 must be positive"}
    applied_stress_mpa = load_n / cross_section_area_mm2
    if applied_stress_mpa == 0:
        return {"error": "applied stress is zero, FOS undefined"}
    fos = yield_strength_mpa / applied_stress_mpa
    return {
        "applied_stress_mpa": round(applied_stress_mpa, 3),
        "yield_strength_mpa": yield_strength_mpa,
        "factor_of_safety": round(fos, 3),
        "pass_fail": "PASS" if fos >= 1.2 else "FAIL (below common 1.2 threshold)",
    }


def convert_units(value: float, from_unit: str, to_unit: str) -> dict:
    """Convert a value between compatible engineering units (force, length, pressure, etc.)."""
    try:
        quantity = value * ureg(from_unit)
        converted = quantity.to(to_unit)
        return {
            "input": f"{value} {from_unit}",
            "output": f"{round(converted.magnitude, 6)} {to_unit}",
            "value": round(converted.magnitude, 6),
        }
    except pint.errors.DimensionalityError:
        return {"error": f"Cannot convert {from_unit} to {to_unit} — incompatible dimensions"}
    except Exception as e:
        return {"error": str(e)}


def lookup_material(material_name: str) -> dict:
    """Look up yield strength, density, and elastic modulus for a known material."""
    key = material_name.strip().lower()
    if key not in MATERIALS:
        available = ", ".join(sorted(MATERIALS.keys()))
        return {"error": f"Material '{material_name}' not in database. Available: {available}"}
    return {"material": material_name, **MATERIALS[key]}


def beam_deflection(load_n: float, length_mm: float, elastic_modulus_mpa: float,
                     moment_of_inertia_mm4: float, support_type: str = "cantilever") -> dict:
    """
    Max deflection for a point load at the free end (cantilever) or
    midspan (simply supported beam).
      Cantilever:        delta = P*L^3 / (3*E*I)
      Simply supported:  delta = P*L^3 / (48*E*I)
    """
    support_type = support_type.strip().lower()
    if elastic_modulus_mpa <= 0 or moment_of_inertia_mm4 <= 0:
        return {"error": "elastic_modulus_mpa and moment_of_inertia_mm4 must be positive"}

    if support_type == "cantilever":
        deflection_mm = (load_n * length_mm ** 3) / (3 * elastic_modulus_mpa * moment_of_inertia_mm4)
    elif support_type in ("simply_supported", "simply supported", "simple"):
        deflection_mm = (load_n * length_mm ** 3) / (48 * elastic_modulus_mpa * moment_of_inertia_mm4)
    else:
        return {"error": f"Unknown support_type '{support_type}'. Use 'cantilever' or 'simply_supported'."}

    return {
        "support_type": support_type,
        "max_deflection_mm": round(deflection_mm, 4),
    }


# --- Tool schema for LLM function calling (Groq / OpenAI-compatible format) ---
TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "calculate_fos",
            "description": "Calculate the Factor of Safety (FOS) for a part under a given load, "
                            "cross-sectional area, and material yield strength.",
            "parameters": {
                "type": "object",
                "properties": {
                    "load_n": {"type": "number", "description": "Applied load in Newtons"},
                    "cross_section_area_mm2": {"type": "number", "description": "Cross-sectional area in mm^2"},
                    "yield_strength_mpa": {"type": "number", "description": "Material yield strength in MPa"},
                },
                "required": ["load_n", "cross_section_area_mm2", "yield_strength_mpa"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_units",
            "description": "Convert a numeric value between engineering units, e.g. kN to lbf, "
                            "mm to inches, MPa to psi.",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number", "description": "Numeric value to convert"},
                    "from_unit": {"type": "string", "description": "Source unit, e.g. 'kN', 'mm', 'MPa'"},
                    "to_unit": {"type": "string", "description": "Target unit, e.g. 'lbf', 'in', 'psi'"},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_material",
            "description": "Look up yield strength, density, and elastic modulus for a known "
                            "engineering material (e.g. 'Al 7075-T6', 'mild steel').",
            "parameters": {
                "type": "object",
                "properties": {
                    "material_name": {"type": "string", "description": "Name of the material"},
                },
                "required": ["material_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "beam_deflection",
            "description": "Calculate maximum beam deflection under a point load, for a cantilever "
                            "or simply supported beam.",
            "parameters": {
                "type": "object",
                "properties": {
                    "load_n": {"type": "number", "description": "Point load in Newtons"},
                    "length_mm": {"type": "number", "description": "Beam length in mm"},
                    "elastic_modulus_mpa": {"type": "number", "description": "Elastic modulus (E) in MPa"},
                    "moment_of_inertia_mm4": {"type": "number", "description": "Second moment of area (I) in mm^4"},
                    "support_type": {"type": "string", "description": "'cantilever' or 'simply_supported'"},
                },
                "required": ["load_n", "length_mm", "elastic_modulus_mpa", "moment_of_inertia_mm4"],
            },
        },
    },
]

FUNCTION_MAP = {
    "calculate_fos": calculate_fos,
    "convert_units": convert_units,
    "lookup_material": lookup_material,
    "beam_deflection": beam_deflection,
}
