"""Explicit display conventions for SAOD's historical A−B tables."""


def core_delta_labels(columns):
    cols = set(columns)
    is_transformation = 'transformation_id' in cols
    is_legacy_rule = {'edge_label', 'pattern_a', 'pattern_b'}.issubset(cols)
    if not (is_transformation or is_legacy_rule):
        return {}
    return {
        'mean_delta': 'Средняя Δ (A − B)',
        'median_delta': 'Медианная Δ (A − B)',
        'expected_delta': 'Ожидаемая Δ (A − B)',
        'delta_definition': 'Направление Δ',
    }
