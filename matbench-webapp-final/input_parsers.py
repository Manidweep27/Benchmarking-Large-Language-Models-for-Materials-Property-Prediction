"""Parsers for multi-format material inputs: Composition, CIF, and Composition files.

Implements Stage 1 (Input) and Stage 4 (Representation / Feature Preparation)
from the Proposed Architecture & Workflow, plus CIF-to-Crystal-Text generation
as used in Welcome_To_Colab.ipynb (MaterialsPropertyPredictor).
"""
from __future__ import annotations

import csv
import io
import json
import math
import re
from pathlib import Path

from features import ELEMENTS, parse_formula

AVOGADRO = 6.02214076e23
_FORMULA_COLS = ("formula", "composition", "comp", "chemical_formula", "reduced_formula", "material")
_DESCR_COLS = ("descr", "description", "crystal_text", "text")
_ID_COLS = ("material_id", "id", "name", "mp_id")
_TARGET_COLS = ("target", "band_gap_target", "band_gap", "formation_energy", "bulk_modulus", "value", "y")


def normalize_formula(formula: str) -> tuple[str, dict[str, float]]:
    """Parse a formula and return (canonical_formula, {element: count})."""
    comp = parse_formula(formula)
    # Build clean display string while preserving readable stoichiometry
    parts = []
    for el, count in comp.items():
        if abs(count - round(count)) < 1e-4:
            n = int(round(count))
            parts.append(el if n == 1 else f"{el}{n}")
        else:
            parts.append(f"{el}{count:g}")
    return "".join(parts), comp


def reduce_composition(comp: dict[str, float]) -> str:
    """Reduce integer atom counts by their GCD (e.g. Ga4As4 -> GaAs)."""
    if not comp:
        raise ValueError("No valid elements found in composition.")
    counts = list(comp.values())
    if all(abs(c - round(c)) < 1e-3 for c in counts):
        ints = [max(1, int(round(c))) for c in counts]
        g = math.gcd(*ints)
        reduced = {el: max(1, int(round(c))) // g for el, c in comp.items()}
        return "".join(el if n == 1 else f"{el}{n}" for el, n in reduced.items())
    total = sum(counts)
    return "".join(f"{el}{c / total:.3g}" for el, c in comp.items())


def _clean_cif_value(raw: str) -> str:
    val = raw.strip()
    if (val.startswith("'") and val.endswith("'")) or (val.startswith('"') and val.endswith('"')):
        val = val[1:-1].strip()
    return val


def _parse_cif_float(raw: str) -> float | None:
    val = _clean_cif_value(raw)
    if not val or val in (".", "?"):
        return None
    val = re.sub(r"\([^)]*\)", "", val)
    try:
        return float(val)
    except ValueError:
        return None


def _infer_crystal_system(sg_num: int | None, a: float | None, b: float | None, c: float | None,
                          alpha: float | None, beta: float | None, gamma: float | None) -> str:
    if sg_num is not None:
        if 1 <= sg_num <= 2:
            return "triclinic"
        if 3 <= sg_num <= 15:
            return "monoclinic"
        if 16 <= sg_num <= 74:
            return "orthorhombic"
        if 75 <= sg_num <= 142:
            return "tetragonal"
        if 143 <= sg_num <= 167:
            return "trigonal"
        if 168 <= sg_num <= 194:
            return "hexagonal"
        if 195 <= sg_num <= 230:
            return "cubic"
    if all(v is not None for v in (a, b, c, alpha, beta, gamma)):
        eq = lambda x, y: abs(x - y) < 1e-2
        if eq(alpha, 90) and eq(beta, 90) and eq(gamma, 90):
            if eq(a, b) and eq(b, c):
                return "cubic"
            if eq(a, b) or eq(b, c) or eq(a, c):
                return "tetragonal"
            return "orthorhombic"
        if eq(alpha, 90) and eq(beta, 90) and eq(gamma, 120) and eq(a, b):
            return "hexagonal"
    return "crystalline"


def _cell_volume(a: float | None, b: float | None, c: float | None,
                 alpha: float | None, beta: float | None, gamma: float | None) -> float | None:
    if any(v is None for v in (a, b, c, alpha, beta, gamma)):
        return None
    ar, br, gr = math.radians(alpha), math.radians(beta), math.radians(gamma)
    term = 1.0 - math.cos(ar) ** 2 - math.cos(br) ** 2 - math.cos(gr) ** 2 + 2.0 * math.cos(ar) * math.cos(br) * math.cos(gr)
    if term <= 0:
        return None
    return a * b * c * math.sqrt(term)


def _cif_tokenize_line(line: str) -> list[str]:
    tokens = []
    i, n = 0, len(line)
    while i < n:
        if line[i].isspace():
            i += 1
            continue
        if line[i] in ("'", '"'):
            q = line[i]
            j = i + 1
            while j < n and not (line[j] == q and (j + 1 == n or line[j + 1].isspace())):
                j += 1
            tokens.append(line[i + 1:j])
            i = j + 1
        elif line[i] == "#":
            break
        else:
            j = i
            while j < n and not line[j].isspace():
                j += 1
            tokens.append(line[i:j])
            i = j
    return tokens


def _parse_cif_pure_python(content: str) -> dict:
    """Pure-Python CIF parser supporting tags and _atom_site loops."""
    lines = content.splitlines()
    tags: dict[str, str] = {}
    atom_rows: list[dict[str, str]] = []

    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        if stripped.lower() == "loop_":
            i += 1
            headers: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("_"):
                headers.append(lines[i].strip().split()[0].lower())
                i += 1
            is_atom_loop = any(h.startswith("_atom_site_") for h in headers)
            row_tokens: list[str] = []
            while i < len(lines):
                s = lines[i].strip()
                if not s or s.startswith("#"):
                    i += 1
                    continue
                if s.lower() == "loop_" or s.startswith("_") or s.lower().startswith("data_"):
                    break
                row_tokens.extend(_cif_tokenize_line(s))
                if len(row_tokens) >= len(headers) and headers:
                    while len(row_tokens) >= len(headers):
                        chunk = row_tokens[:len(headers)]
                        row_tokens = row_tokens[len(headers):]
                        if is_atom_loop:
                            atom_rows.append(dict(zip(headers, chunk)))
                i += 1
            continue
        if stripped.startswith("_"):
            parts = _cif_tokenize_line(stripped)
            if len(parts) >= 2:
                tags[parts[0].lower()] = " ".join(parts[1:])
            elif len(parts) == 1 and i + 1 < len(lines) and lines[i + 1].strip().startswith(";"):
                # Multi-line semicolon value
                i += 1
                buf = []
                while i < len(lines) and not lines[i].startswith(";"):
                    buf.append(lines[i])
                    i += 1
                tags[parts[0].lower()] = "\n".join(buf)
        i += 1

    a = _parse_cif_float(tags.get("_cell_length_a", ""))
    b = _parse_cif_float(tags.get("_cell_length_b", ""))
    c = _parse_cif_float(tags.get("_cell_length_c", ""))
    alpha = _parse_cif_float(tags.get("_cell_angle_alpha", ""))
    beta = _parse_cif_float(tags.get("_cell_angle_beta", ""))
    gamma = _parse_cif_float(tags.get("_cell_angle_gamma", ""))
    volume = _parse_cif_float(tags.get("_cell_volume", "")) or _cell_volume(a, b, c, alpha, beta, gamma)

    sg_hm = (tags.get("_symmetry_space_group_name_h-m")
             or tags.get("_space_group_name_h-m_alt")
             or tags.get("_symmetry_space_group_name_hall")
             or "P 1")
    sg_hm = _clean_cif_value(sg_hm)
    sg_num_raw = _parse_cif_float(tags.get("_symmetry_int_tables_number", "")
                                  or tags.get("_space_group_it_number", ""))
    sg_num = int(sg_num_raw) if sg_num_raw is not None else None

    # Extract composition from atom sites first (most accurate for unit cell), else formula tags
    site_comp: dict[str, float] = {}
    for row in atom_rows:
        sym_raw = row.get("_atom_site_type_symbol") or row.get("_atom_site_label") or ""
        m = re.match(r"([A-Z][a-z]?)", sym_raw.strip())
        if not m:
            continue
        el = m.group(1)
        if el not in ELEMENTS.index:
            continue
        occ = _parse_cif_float(row.get("_atom_site_occupancy", "1"))
        mult = _parse_cif_float(row.get("_atom_site_symmetry_multiplicity", "1"))
        weight = (occ if occ is not None else 1.0) * (mult if mult is not None else 1.0)
        site_comp[el] = site_comp.get(el, 0.0) + max(weight, 0.0)

    tag_formula = _clean_cif_value(
        tags.get("_chemical_formula_sum")
        or tags.get("_chemical_formula_structural")
        or tags.get("_chemical_formula_moiety")
        or ""
    )
    if site_comp:
        formula = reduce_composition(site_comp)
        unit_comp = site_comp
    elif tag_formula:
        # Handle space-separated formula sum like "Li Fe P O4" or "Ga4 As4"
        compact = tag_formula.replace(" ", "")
        _, parsed = normalize_formula(compact)
        formula = reduce_composition(parsed)
        unit_comp = parsed
    else:
        raise ValueError("Could not find atomic sites or chemical formula in this CIF file.")

    # Validate parsed formula against known elements
    _, comp_norm = normalize_formula(formula)
    n_sites = len(atom_rows) if atom_rows else int(round(sum(unit_comp.values())))
    crystal_system = _infer_crystal_system(sg_num, a, b, c, alpha, beta, gamma)

    density = None
    if volume and volume > 0 and unit_comp:
        mass_g_mol = sum(float(ELEMENTS.loc[el, "AtomicWeight"]) * n for el, n in unit_comp.items() if el in ELEMENTS.index)
        density = (mass_g_mol / AVOGADRO) / (volume * 1e-24)

    return {
        "formula": formula,
        "composition": comp_norm,
        "space_group": sg_hm,
        "space_group_number": sg_num,
        "crystal_system": crystal_system,
        "a": a, "b": b, "c": c,
        "alpha": alpha, "beta": beta, "gamma": gamma,
        "volume": volume,
        "density": density,
        "sites": n_sites,
    }


def generate_crystal_description(info: dict) -> str:
    """Generate a Robocrystallographer-style crystal text description from CIF metadata."""
    parts = [f"A {info.get('crystal_system', 'crystalline')} crystal structure of {info['formula']}"]
    sg = info.get("space_group")
    sg_num = info.get("space_group_number")
    if sg and sg_num:
        parts.append(f"(space group {sg}, #{sg_num})")
    elif sg:
        parts.append(f"(space group {sg})")
    if info.get("sites"):
        parts.append(f"with {info['sites']} atomic sites per unit cell")

    desc = " ".join(parts) + "."
    if all(info.get(k) is not None for k in ("a", "b", "c")):
        lattice = f" Lattice parameters: a = {info['a']:.3f} Å, b = {info['b']:.3f} Å, c = {info['c']:.3f} Å"
        if all(info.get(k) is not None for k in ("alpha", "beta", "gamma")):
            lattice += f" (α = {info['alpha']:.1f}°, β = {info['beta']:.1f}°, γ = {info['gamma']:.1f}°)"
        desc += lattice + "."
    if info.get("volume"):
        vol_str = f" Unit cell volume is {info['volume']:.2f} Å³"
        if info.get("sites"):
            vol_str += f" ({info['volume'] / info['sites']:.2f} Å³/atom)"
        desc += vol_str + "."
    if info.get("density"):
        desc += f" Estimated crystal density is {info['density']:.2f} g/cm³."
    return desc


def clean_cif(content: str) -> str:
    """Strip auto-generated pymatgen header comments per LLM4Mat-Bench (Section 3.1.2)."""
    lines = [ln for ln in content.splitlines() if ln.strip().lower() != "# generated using pymatgen"]
    return "\n".join(lines).strip()


def parse_cif(content: str) -> dict:
    """Parse a CIF string (using pymatgen if available, else pure Python) and generate crystal text."""
    if not content or not isinstance(content, str) or not content.strip():
        raise ValueError("CIF content is empty.")

    info: dict | None = None
    try:
        from pymatgen.core import Structure
        s = Structure.from_str(content, fmt="cif")
        sg, sg_num = s.get_space_group_info()
        info = {
            "formula": s.composition.reduced_formula,
            "composition": {str(el): float(amt) for el, amt in s.composition.reduced_composition.items()},
            "space_group": sg,
            "space_group_number": int(sg_num),
            "crystal_system": _infer_crystal_system(
                int(sg_num), s.lattice.a, s.lattice.b, s.lattice.c,
                s.lattice.alpha, s.lattice.beta, s.lattice.gamma
            ),
            "a": float(s.lattice.a), "b": float(s.lattice.b), "c": float(s.lattice.c),
            "alpha": float(s.lattice.alpha), "beta": float(s.lattice.beta), "gamma": float(s.lattice.gamma),
            "volume": float(s.volume),
            "density": float(s.density),
            "sites": len(s),
        }
    except ImportError:
        info = None
    except Exception:
        info = None

    if info is None:
        info = _parse_cif_pure_python(content)

    info["description"] = generate_crystal_description(info)
    info["cleaned_cif"] = clean_cif(content)
    return info


def _find_col(headers: list[str], candidates: tuple[str, ...]) -> int | None:
    lowered = [h.strip().lower() for h in headers]
    for cand in candidates:
        if cand in lowered:
            return lowered.index(cand)
    return None


def parse_composition_file(content: str, filename: str = "", max_items: int = 200) -> list[dict]:
    """Parse a composition file (.csv, .tsv, .json, or .txt) into material records.

    Each returned item contains:
      material_id, formula, description (optional), target (optional float)
    """
    if not content or not content.strip():
        raise ValueError("Uploaded composition file is empty.")

    ext = Path(filename).suffix.lower() if filename else ""
    text = content.strip()
    items: list[dict] = []

    if ext == ".json" or text.startswith("[") or text.startswith("{"):
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in composition file: {e}") from e
        if isinstance(payload, dict):
            payload = payload.get("materials") or payload.get("items") or [payload]
        if not isinstance(payload, list):
            raise ValueError("JSON composition file must be an object or a list of materials.")
        for idx, row in enumerate(payload[:max_items], 1):
            if isinstance(row, str):
                formula, _ = normalize_formula(row)
                items.append({"material_id": f"mat-{idx}", "formula": formula, "description": "", "target": None})
            elif isinstance(row, dict):
                raw_f = row.get("formula") or row.get("composition") or row.get("comp") or ""
                formula, _ = normalize_formula(str(raw_f))
                descr = str(row.get("description") or row.get("descr") or "").strip()
                mid = str(row.get("material_id") or row.get("id") or f"mat-{idx}").strip()
                tgt = row.get("target")
                items.append({
                    "material_id": mid,
                    "formula": formula,
                    "description": descr,
                    "target": float(tgt) if tgt is not None and str(tgt) != "" else None,
                })
        if not items:
            raise ValueError("No valid compositions found in JSON file.")
        return items

    # Check CSV / TSV (ignore leading # comment lines when sniffing delimiter)
    non_comment_lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    first_line = non_comment_lines[0] if non_comment_lines else ""
    is_delimited = ext in (".csv", ".tsv") or (
        ext not in (".txt", ".comp") and ("," in first_line or "\t" in first_line)
    )
    if is_delimited:
        delim = "\t" if ext == ".tsv" or ("\t" in first_line and "," not in first_line) else ","
        reader = list(csv.reader(io.StringIO("\n".join(non_comment_lines)), delimiter=delim))
        if not reader:
            raise ValueError("CSV composition file has no rows.")

        first = [c.strip() for c in reader[0]]
        f_idx = _find_col(first, _FORMULA_COLS)
        d_idx = _find_col(first, _DESCR_COLS)
        id_idx = _find_col(first, _ID_COLS)
        t_idx = _find_col(first, _TARGET_COLS)

        start_row = 1 if f_idx is not None else 0
        if f_idx is None:
            # Check if first row looks like header without standard name, else assume col 0 is formula
            try:
                parse_formula(first[0])
                f_idx = 0
            except ValueError:
                start_row = 1
                f_idx = 0

        for row_num, row in enumerate(reader[start_row:start_row + max_items], start=start_row + 1):
            if not row or not any(cell.strip() for cell in row):
                continue
            raw_f = row[f_idx].strip() if f_idx < len(row) else ""
            if not raw_f or raw_f.startswith("#"):
                continue
            try:
                formula, _ = normalize_formula(raw_f)
            except ValueError as e:
                raise ValueError(f"Line {row_num} ('{raw_f}'): {e}") from e
            descr = row[d_idx].strip() if d_idx is not None and d_idx < len(row) else ""
            mid = row[id_idx].strip() if id_idx is not None and id_idx < len(row) else f"mat-{len(items) + 1}"
            tgt = None
            if t_idx is not None and t_idx < len(row) and row[t_idx].strip():
                try:
                    tgt = float(row[t_idx].strip())
                except ValueError:
                    tgt = None
            items.append({"material_id": mid, "formula": formula, "description": descr, "target": tgt})
        if not items:
            raise ValueError("No valid chemical formulas found in CSV file.")
        return items

    # Plain text (.txt / .comp): one formula per line (optional "| description" or "# comment")
    for line_num, raw_line in enumerate(text.splitlines()[:max_items], 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        descr = ""
        if "|" in line:
            line, descr = [p.strip() for p in line.split("|", 1)]
        try:
            formula, _ = normalize_formula(line)
        except ValueError as e:
            raise ValueError(f"Line {line_num} ('{line}'): {e}") from e
        items.append({"material_id": f"mat-{len(items) + 1}", "formula": formula, "description": descr, "target": None})

    if not items:
        raise ValueError("No valid chemical formulas found in composition file.")
    return items
