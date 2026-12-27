"""Explain ambiguous structural steps and leave-one-out ranking."""
import numpy as np
import pandas as pd
import streamlit as st


def _show_experimental_loo(details, key):
    if not isinstance(details, pd.DataFrame) or details.empty:
        return
    if not st.checkbox("Экспериментальная проверка нескольких отклонений по LOO", key=key + "_experiment"):
        return
    st.caption(
        "Каждая точка сравнивается с линейным прогнозом по остальным; масштаб рассчитан без неё. "
        "Он не меньше 2% диапазона оставшихся значений. "
        "Это исследовательская подсказка, а не доказательство ошибки. Порог 3 не калиброван: "
        "сигналы встречались и в неизменённых рядах; нелинейность может влиять на оценку. "
        "Результат не меняет статусы и отбор веществ."
    )
    if "loo_training_score" not in details:
        st.info("Для этой диагностики повторно запустите расчёт.")
        return
    scores = pd.to_numeric(details["loo_training_score"], errors="coerce")
    finite = np.isfinite(scores)
    available = details.loc[finite].copy()
    available["loo_training_score"] = scores.loc[finite]
    st.write(f"Строк диагностики: оценено: {len(available)}; без оценки: {len(details) - len(available)}.")
    if len(available) != len(details):
        st.caption("Строки без оценки не проверены этим способом; одна запись может входить в несколько рядов.")
    if available.empty:
        st.info("Нет подходящего ряда. Требуется не менее пяти точек с числовой координатой.")
        return
    threshold = st.number_input(
        "Порог исследовательской оценки LOO", min_value=0.5, max_value=1000.0,
        value=3.0, step=0.5, key=key + "_threshold",
    )
    if st.checkbox("Сравнить прогнозы крайних веществ", key=key + "_endpoints"):
        from .saod_endpoint_diagnostic import endpoint_comparisons
        endpoints = endpoint_comparisons(details)
        st.caption(
            "Сравниваются линейный прогноз и квадратичная экстраполяция по трём ближайшим "
            "веществам без проверяемой точки. Границы — сравнение моделей, не доверительный "
            "интервал. Оценка показывает расстояние до границ в единицах масштаба LOO. "
            "Она экспериментальная, не калибрована и не меняет статусы. "
            "Другой конец ряда участвует в прогнозах и может скрывать одновременно "
            "присутствующие ошибки на обоих концах."
        )
        if endpoints.empty:
            st.info("Нет крайних точек с подходящими числовыми координатами.")
        else:
            st.dataframe(endpoints.rename(columns={
                "series_id": "Ряд", "record_ids": "ID записей", "names": "Вещества",
                "series_coordinate": "Координата", "property_value": "Свойство",
                "linear_prediction": "Линейный прогноз", "quadratic_prediction": "Квадратичный прогноз",
                "prediction_min": "Нижний прогноз", "prediction_max": "Верхний прогноз",
                "training_scale": "Масштаб LOO", "distance_to_interval": "Расстояние до диапазона",
                "interval_score": "Исследовательская оценка",
            }), hide_index=True, use_container_width=True)
    selected = available[available["loo_training_score"].ge(threshold)]
    st.write(f"Точек для ручной проверки: {len(selected)} из {len(available)}.")
    if selected.empty:
        return
    columns = [c for c in (
        "series_id", "record_ids", "names", "smiles", "series_coordinate",
        "property_value", "loo_own_series_residual", "loo_training_scale",
        "loo_training_score", "loo_rank_in_series", "own_series_status"
    ) if c in selected]
    st.dataframe(
        selected.sort_values("loo_training_score", ascending=False)[columns].rename(columns={
            "series_id": "Ряд", "record_ids": "ID записей", "names": "Вещества",
            "smiles": "SMILES", "series_coordinate": "Координата", "property_value": "Свойство",
            "loo_own_series_residual": "Отклонение LOO", "loo_training_scale": "Масштаб без точки",
            "loo_training_score": "Исследовательская оценка LOO", "loo_rank_in_series": "Место LOO",
            "own_series_status": "Статус точки",
        }), hide_index=True, use_container_width=True,
    )


def show(result, key):
    edges = result.get("own_series_edges")
    details = result.get("own_series_details")
    _show_experimental_loo(details, key)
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
