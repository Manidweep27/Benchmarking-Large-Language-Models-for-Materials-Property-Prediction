"""Read a CIF crystal structure file with pymatgen."""


def read_cif(content):
    """Return the formula and basic structure facts. Raises ValueError if unreadable."""
    try:
        from pymatgen.core import Structure
    except ImportError:
        raise ValueError("CIF reading needs pymatgen. Run: pip install pymatgen")
    try:
        s = Structure.from_str(content, fmt="cif")
        space_group = s.get_space_group_info()[0]
    except Exception:
        raise ValueError("This file could not be read as a CIF structure.")
    return {
        "formula": s.composition.reduced_formula,
        "space_group": space_group,
        "a": s.lattice.a, "b": s.lattice.b, "c": s.lattice.c,
        "sites": len(s),
    }
