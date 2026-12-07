"""Page-level consistency for transcribed mathematics (Iteration 4, 4.6-A6).

A symbol the models misread on one line is often written unambiguously elsewhere on the
same page.  Each rule needs evidence from the page itself, never from a file name or a
reference answer.
"""
import re

GREEK_TRIO = re.compile(r'\\beta(?![A-Za-z]).*\\gamma(?![A-Za-z])|\\gamma(?![A-Za-z]).*\\beta(?![A-Za-z])', re.S)


def _latex_fields(items):
    """Yield (container, key) for every LaTeX string in the page items."""
    for item in items:
        if isinstance(item.get('latex'), str):
            yield item, 'latex'
        for segment in item.get('segments') or []:
            if isinstance(segment.get('latex'), str):
                yield segment, 'latex'


def harmonise(items):
    """Apply the page rules in place; return a list of the changes made."""
    fields = list(_latex_fields(items))
    page = '\n'.join(container[key] for container, key in fields)
    changes = []

    def rewrite(pattern, replacement, condition=True, within=None):
        if not condition:
            return
        for container, key in fields:
            value = container[key]
            if within is not None and not within(value):
                continue
            new = re.sub(pattern, replacement, value)
            if new != value:
                changes.append({'before': value, 'after': new})
                container[key] = new

    # A digit never carries a subscript: "6_k" beside b_n, b_k on the page is b_k.
    rewrite(r'(?<![\w.\\])6(?=\s*_)', 'b', re.search(r'(?<![\w\\])b\s*_', page))
    # Asymptotic notation: a small theta applied like \Omega(...) is Big-Theta.
    rewrite(r'\\theta(?=\s*\()', r'\\Theta', re.search(r'\\Omega\s*\(', page))
    # |a| + |\beta| + |\gamma|: a Latin "a" written in a run of Greek letters is alpha.
    rewrite(r'(?<![A-Za-z\\])a(?![A-Za-z])', r'\\alpha ', within=lambda value: bool(GREEK_TRIO.search(value)))
    return changes
