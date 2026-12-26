"""Local SAOD analogue explorer."""
import streamlit as st
from .saod_analogs import compare, trends

LABEL = dict(context="Контекст", relation="Метки", core="Общее ядро", change="Замена A → B",
             similarity="Сходство", delta="Δ (B − A)", neighbors="Соседей", cores="Ядер",
             median="Медиана Δ", minimum="Мин. Δ", maximum="Макс. Δ", up="Рост", down="Снижение",
             equal="Без изменения", smiles="SMILES", groups="Группы", value="Свойство",
             ids="ID записей", name="Название", conflict="Конфликт", n="Измерений")
for key in ("smiles", "groups", "value", "name", "ids", "conflict", "n"):
    for side in ("a", "b"):
        LABEL[key + "_" + side] = LABEL[key] + " " + side.upper()


@st.cache_data(max_entries=4, show_spinner=False)
def _analyse(data):
    return compare(data)


def show(result, key):
    data = result.get("processed")
    if data is None or data.empty or result.get("status") == "failed":
        return
    if not st.checkbox("Структурные аналоги и изменения свойства", key=key):
        return
    st.caption("Свойство в шкале расчёта SAOD · " + result.get("analog_property", "сохранённый расчёт"))
    st.caption("Сравнение внутри указанного контекста. CTX_DEFAULT означает, что условия не заданы. "
               "Для повторных измерений используется медиана. Кандидаты не влияют на тревоги SAOD.")
    with st.spinner("Поиск общих ядер и структурных замен…"):
        pairs, nodes = _analyse(data[["experimental_context_id", "valid_structure", "canonical_smiles",
                                      "property_value", "record_id", "name", "duplicate_conflict"]])
    if nodes.empty:
        st.info("Нет распознанных структур с конечным значением свойства.")
        return
    st.write(f"Структур с соседями внутри своего контекста — {sum(nodes.neighbors > 0)} из {len(nodes)}.")
    with st.expander("Все структуры и число соседей"):
        st.dataframe(nodes.rename(columns=LABEL), hide_index=True, use_container_width=True)
    if pairs.empty:
        st.info("Нет подходящих пар. Проверьте состав набора и условия измерений.")
        return
    st.caption("Пары по одному разрезу связи или по сходству Morgan ≥ 0,50 (до пяти ближайших "
               "от каждой структуры, с учётом стереохимии и числа фрагментов). "
               "Разные метки указывают на различие распознанных групп. * обозначает место соединения.")
    mode = st.radio("Показать пары", ["Все", "Разные группы", "Одна замена"], horizontal=True, key=key+"_mode")
    if mode == "Разные группы":
        pairs = pairs[pairs.relation.eq("разные")]
    elif mode == "Одна замена":
        pairs = pairs[pairs.core.ne("")]
    if pairs.empty:
        st.info("В этой категории нет пар.")
        return
    table = trends(pairs)
    if not table.empty:
        st.markdown("**Повторяющиеся замены**")
        st.caption("Одна медиана Δ на ядро. Показаны замены на двух и более ядрах без конфликтующих "
                   "измерений. Совпадение направления изменения не доказывает причинную связь.")
        st.dataframe(table.rename(columns=LABEL), hide_index=True, use_container_width=True)
    change = st.selectbox("Замена A → B", ["Все"] + sorted(set(pairs.change) - {""}), key=key+"_change")
    if change != "Все":
        pairs = pairs[pairs.change.eq(change)]
    names = {r.smiles: (r.name + " " + r.smiles).strip() for r in nodes.itertuples()}
    selected = st.selectbox("Вещество в паре", [None] + sorted(set(pairs.smiles_a) | set(pairs.smiles_b)),
                            format_func=lambda s: names.get(s, "Все"), key=key+"_item")
    if selected:
        pairs = pairs[pairs.smiles_a.eq(selected) | pairs.smiles_b.eq(selected)]
    first = ["smiles_a","smiles_b","value_a","value_b","delta","change","core","similarity","groups_a","groups_b"]
    view = pairs.sort_values("similarity", ascending=False)[first + [k for k in pairs if k not in first]]
    st.write(f"Подходящих пар — {len(view)}")
    st.dataframe(view.rename(columns=LABEL), hide_index=True, use_container_width=True)
    if st.checkbox("Сравнить структуры A и B", key=key+"_draw"):
        from rdkit import Chem
        from rdkit.Chem import Draw
        choices = {i: f"{r.ids_a} → {r.ids_b}  ·  Δ {r.delta:+.5g}" for i, r in view.iterrows()}
        idx = st.selectbox("Пара", list(choices), format_func=choices.get, key=key+"_pair")
        row = view.loc[idx]
        for column, side in zip(st.columns(2), ("a", "b")):
            mol = Chem.MolFromSmiles(row["smiles_"+side])
            column.image(Draw.MolToImage(mol, size=(440, 260)),
                         caption=f"{side.upper()} · {row['name_'+side]} · {row['value_'+side]:.6g}")
            column.write(row["groups_"+side])
            column.code(row["smiles_"+side])
        st.write(row.change or "Сходство без выделенной замены", f"Δ = {row.delta:+.6g}")
        if row.conflict_a or row.conflict_b:
            st.warning("Есть конфликт измерений. Пара исключена из сводки замен.")
    st.download_button("Скачать выбранные пары CSV", view.to_csv(index=False).encode("utf-8-sig"),
                       "saod_pairs.csv", "text/csv", key=key+"_csv")
