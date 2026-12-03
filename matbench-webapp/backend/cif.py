"""Read a CIF crystal structure file and generate a deterministic text description."""
from collections import Counter


def clean_cif(content):
    """Strip auto-generated pymatgen header comments per LLM4Mat-Bench (Section 3.1.2)."""
    lines = [ln for ln in content.splitlines() if ln.strip().lower() != "# generated using pymatgen"]
    return "\n".join(lines).strip()


def _fallback_description(structure, formula, space_group, crystal_system):
    """Deterministic pymatgen crystal description styled after Robocrystallographer."""
    lat = structure.lattice
    parts = [
        f"{formula} crystallizes in the {crystal_system} {space_group} space group "
        f"(volume {structure.volume:.2f} Å³, density {structure.density:.2f} g/cm³).",
        f"Lattice parameters are a = {lat.a:.2f} Å, b = {lat.b:.2f} Å, c = {lat.c:.2f} Å "
        f"(α = {lat.alpha:.1f}°, β = {lat.beta:.1f}°, γ = {lat.gamma:.1f}°).",
    ]

    try:
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        sym = SpacegroupAnalyzer(structure).get_symmetrized_structure()
        rep_sites = [group[0] for group in sym.equivalent_sites][:8]
    except Exception:
        seen = set()
        rep_sites = []
        for site in structure:
            el = site.specie.symbol
            if el not in seen:
                seen.add(el)
                rep_sites.append(site)

    for site in rep_sites[:8]:
        el = site.specie.symbol
        neighbors = [n for n in structure.get_neighbors(site, 3.2) if n.nn_distance > 0.4]
        if not neighbors:
            continue
        min_d = min(n.nn_distance for n in neighbors)
        # Keep first coordination shell (within 25% of shortest bond distance)
        shell = [n for n in neighbors if n.nn_distance <= min_d * 1.25]
        counts = Counter(n.specie.symbol for n in shell)
        bond_desc = ", ".join(f"{cnt} {nb_el}" for nb_el, cnt in sorted(counts.items()))
        avg_d = sum(n.nn_distance for n in shell) / len(shell)
        parts.append(
            f"{el} is coordinated to {bond_desc} atom(s) with an average bond length of {avg_d:.2f} Å."
        )
    return " ".join(parts)


def describe_structure(structure, formula, space_group, crystal_system):
    """Generate a Robocrystallographer description if installed, else pymatgen fallback."""
    try:
        from robocrys import StructureCondenser, StructureDescriber
        condensed = StructureCondenser().condense_structure(structure)
        text = StructureDescriber().describe(condensed)
        if text and len(text.split()) >= 5:
            return text.strip(), "robocrystallographer"
    except Exception:
        pass
    return _fallback_description(structure, formula, space_group, crystal_system), "pymatgen"


def read_cif(content):
    """Return formula, lattice facts, cleaned CIF, and crystal description."""
    try:
        from pymatgen.core import Structure
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    except ImportError:
        raise ValueError("CIF reading needs pymatgen. Run: pip install pymatgen")
    try:
        s = Structure.from_str(content, fmt="cif")
        sga = SpacegroupAnalyzer(s)
        space_group = sga.get_space_group_symbol()
        crystal_system = sga.get_crystal_system()
    except Exception:
        raise ValueError("This file could not be read as a CIF structure.")

    formula = s.composition.reduced_formula
    description, desc_source = describe_structure(s, formula, space_group, crystal_system)
    return {
        "formula": formula,
        "space_group": space_group,
        "crystal_system": crystal_system,
        "a": s.lattice.a,
        "b": s.lattice.b,
        "c": s.lattice.c,
        "alpha": s.lattice.alpha,
        "beta": s.lattice.beta,
        "gamma": s.lattice.gamma,
        "volume": s.volume,
        "density": s.density,
        "sites": len(s),
        "cleaned_cif": clean_cif(content),
        "description": description,
        "description_source": desc_source,
    }
