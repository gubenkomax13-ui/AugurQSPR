"""Explain ambiguous structural steps and leave-one-out ranking."""
import pandas as pd
import streamlit as st


def show(result, key):
    edges = result.get("own_series_edges")
    details = result.get("own_series_details")
    broken = (
        edges[edges.edge_status.eq("нарушение шага ряда")]
        if isinstance(edges, pd.DataFrame) and "edge_status" in edges
        else pd.DataFrame()
    )
    if broken.empty:
        if isinstance(details, pd.DataFrame) and not details.empty:
            if st.checkbox("Показать ранжирование LOO", key=key + "_loo"):
                st.caption(
                    "Порядок по отклонению от линейного прогноза без точки. "
                    "Лидер есть даже при отсутствии ошибки; проверяйте ряд и условия измерений."
                )
                if "loo_rank_in_series" not in details:
                    st.info("Для ранжирования LOO повторно запустите расчёт.")
                else:
                    columns = [c for c in [
                        "series_id", "record_ids", "names", "smiles", "series_coordinate",
                        "property_value", "loo_expected_from_own_series", "loo_own_series_residual",
                        "loo_rank_in_series", "own_series_status"
                    ] if c in details]
                    st.dataframe(
                        details.sort_values(["series_id", "loo_rank_in_series"], na_position="last")[columns]
                        .rename(columns={
                            "series_id": "Ряд", "record_ids": "ID записей", "names": "Вещества",
                            "smiles": "SMILES", "series_coordinate": "Координата",
                            "property_value": "Свойство", "loo_expected_from_own_series": "Прогноз без точки",
                            "loo_own_series_residual": "Отклонение LOO",
                            "loo_rank_in_series": "Место LOO", "own_series_status": "Статус точки",
                        }),
                        hide_index=True, use_container_width=True,
                    )
        return
    st.warning(
        f"Обнаружены нарушения шагов структурных рядов: {len(broken)}. "
        "Проверьте обе стороны каждого шага; источник отклонения не установлен. "
        "Ряд может оставаться опорным по действующему критерию точек."
    )
    with st.expander("Нарушенные шаги и подсказка LOO"):
        st.caption(
            "Один ошибочный результат может влиять на соседние шаги. "
            "Место LOO показывает порядок по отклонению от линейного прогноза без точки. "
            "Лидер есть даже при отсутствии ошибки, а нелинейность может искажать сравнение."
        )
        labels = {
            "series_id": "Ряд", "coordinate_from": "Координата A",
            "coordinate_to": "Координата B", "compound_from_ids": "ID A",
            "compound_to_ids": "ID B", "property_from": "Свойство A",
            "property_to": "Свойство B", "delta_property": "B − A",
            "delta_score": "Оценка шага", "edge_status": "Статус шага",
        }
        st.dataframe(broken.rename(columns=labels), hide_index=True, use_container_width=True)
        if isinstance(details, pd.DataFrame) and "loo_rank_in_series" in details:
            ranked = details[details.series_id.isin(broken.series_id)].copy()
            columns = [c for c in [
                "series_id", "record_ids", "names", "smiles", "series_coordinate",
                "property_value", "loo_expected_from_own_series", "loo_own_series_residual",
                "loo_rank_in_series", "adjacent_broken_steps", "own_series_status"
            ] if c in ranked]
            renamed = {
                "series_id": "Ряд", "record_ids": "ID записей", "names": "Вещества",
                "smiles": "SMILES", "series_coordinate": "Координата",
                "property_value": "Свойство", "loo_expected_from_own_series": "Прогноз без точки",
                "loo_own_series_residual": "Отклонение LOO", "loo_rank_in_series": "Место LOO",
                "adjacent_broken_steps": "Соседних нарушенных шагов",
                "own_series_status": "Статус точки",
            }
            ranked = ranked.sort_values(["series_id", "loo_rank_in_series"], na_position="last")
            st.dataframe(ranked[columns].rename(columns=renamed), hide_index=True, use_container_width=True)
        else:
            st.info("Для ранжирования LOO повторно запустите расчёт.")
