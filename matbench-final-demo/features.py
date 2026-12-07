"""Turn a chemical formula into numeric features (composition-based)."""
import re
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
ELEMENTS = pd.read_csv(DATA / "elements.csv").set_index("element").fillna(0.0)
TOKEN = re.compile(r"([A-Z][a-z]?)|(\d+(?:\.\d+)?|\.\d+)|([\(\[])|([\)\]])")


def parse_formula(formula):
    """'Ca3(PO4)2' -> {'Ca': 3, 'P': 2, 'O': 8}. Raises ValueError if invalid."""
    text = (formula or "").replace(" ", "")
    if not text or len(text) > 100:
        raise ValueError("Enter a chemical formula, for example SiO2.")
    stack, last, pos = [{}], None, 0

    def add(target, items, factor=1.0):
        for el, n in items.items():
            target[el] = target.get(el, 0.0) + n * factor

    while pos < len(text):
        m = TOKEN.match(text, pos)
        if not m:
            raise ValueError(f"Unexpected character '{text[pos]}' in formula.")
        element, number, opening, closing = m.groups()
        if number:
            if last is None:
                raise ValueError("A number must follow an element or a bracket.")
            add(stack[-1], last, float(number) - 1)
            last = None
        else:
            if element:
                if element not in ELEMENTS.index:
                    raise ValueError(f"Unknown element '{element}'. Symbols are case sensitive.")
                last = {element: 1.0}
                add(stack[-1], last)
            elif opening:
                stack.append({})
                last = None
            else:
                if len(stack) == 1:
                    raise ValueError("Brackets do not match.")
                last = stack.pop()
                add(stack[-1], last)
        pos = m.end()
    if len(stack) != 1:
        raise ValueError("Brackets do not match.")
    comp = {el: n for el, n in stack[0].items() if n > 0}
    if not comp:
        raise ValueError("The formula has no elements.")
    return comp


def canonical_formula(formula):
    """Format formula alphabetically with explicit counts (e.g. 'MgO' -> 'Mg1O1') to match CrabNet CSVs."""
    comp = parse_formula(formula)
    parts = []
    for el, count in sorted(comp.items()):
        num = str(int(round(count))) if abs(count - round(count)) < 1e-6 else f"{count:g}"
        parts.append(f"{el}{num}")
    return "".join(parts)


def featurize(formula):
    """Weighted mean, spread, min, max and range of element properties."""
    comp = parse_formula(formula)
    props = ELEMENTS.loc[list(comp)].to_numpy(dtype=float)
    w = np.array(list(comp.values()))
    w = w / w.sum()
    mean = w @ props
    dev = w @ np.abs(props - mean)
    lo, hi = props.min(axis=0), props.max(axis=0)
    extra = [len(comp), w.max(), w.min()]
    return np.concatenate([mean, dev, lo, hi, hi - lo, extra])
