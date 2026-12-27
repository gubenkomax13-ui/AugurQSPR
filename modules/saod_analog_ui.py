"""Local SAOD analogue explorer."""
import streamlit as st
from .saod_analogs import compare, trends, ORDER_CHANGE

LABEL = dict(chain="Цепь", location="Связь", position="Положение C=C", branches="Точек ветвления",
             geometry="E/Z", constitution="Алкен без стереометок", count="Пар",
             context="Контекст", relation="Метки", core="Общее ядро", change="Замена A → B",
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
    _show_map(data, key)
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
    st.caption("Алканы и моноалкены с одинаковым скелетом сопоставляются без порога. "
               "Другие пары по одному разрезу связи или по сходству Morgan ≥ 0,50 (до пяти ближайших "
               "от каждой структуры, с учётом стереохимии и числа фрагментов). "
               "Разные метки указывают на различие распознанных групп. * обозначает место соединения.")
    mode = st.radio("Показать пары", ["Все", "Разные группы", "Одна замена", ORDER_CHANGE], horizontal=True, key=key+"_mode")
    if mode == "Разные группы":
        pairs = pairs[pairs.relation.eq("разные")]
    elif mode == "Одна замена":
        pairs = pairs[pairs.core.ne("")]
    elif mode == ORDER_CHANGE:
        pairs = pairs[pairs.change.eq(ORDER_CHANGE)]
    if pairs.empty:
        st.info("В этой категории нет пар.")
        return
    if mode == ORDER_CHANGE:
        st.caption("A — алкан, B — моноалкен. Номер связи отсчитывается от ближайшего конца "
                   "самой длинной цепи с C=C. E/Z указывается для алкена. «?» — геометрия "
                   "не задана, «-» — неприменима. Сопоставление по скелету не различает R/S.")
        for field, col in zip(("chain", "location", "geometry"), st.columns(3)):
            options = sorted(pairs[field].unique())
            choice = col.selectbox(LABEL[field], ["Все"] + options, key=key+"_"+field)
            if choice != "Все":
                pairs = pairs[pairs[field].eq(choice)]
        clean = pairs[~pairs.conflict_a & ~pairs.conflict_b]
        if not clean.empty:
            summary = clean.groupby(["context","chain","location"]).delta.agg(
                count="size", median="median", up=lambda x: (x > 0).sum(),
                down=lambda x: (x < 0).sum(), equal=lambda x: (x == 0).sum()).reset_index()
            st.caption("Сводка по выбранным категориям без конфликтующих измерений. Каждый изомер учитывается отдельно.")
            st.dataframe(summary.rename(columns=LABEL), hide_index=True, use_container_width=True)
            stereo = clean.pivot_table(index=["context","smiles_a","constitution"],
                                       columns="geometry",values="value_b",aggfunc="median")
            if {"E","Z"} <= set(stereo):
                both = stereo[["E","Z"]].dropna()
                if not both.empty:
                    st.markdown("**Влияние геометрии двойной связи**")
                    st.dataframe(both.assign(**{"Δ (Z − E)": both.Z-both.E}).reset_index().rename(columns=LABEL),
                                 hide_index=True, use_container_width=True)
    table = trends(pairs)
    if not table.empty:
        st.markdown("**Повторяющиеся замены**")
        st.caption("Одна медиана Δ на ядро. Показаны замены на двух и более ядрах без конфликтующих "
                   "измерений. Совпадение направления изменения не доказывает причинную связь.")
        st.dataframe(table.rename(columns=LABEL), hide_index=True, use_container_width=True)
    change = "Все" if mode == ORDER_CHANGE else st.selectbox(
        "Замена A → B", ["Все"] + sorted(set(pairs.change) - {""}), key=key+"_change")
    if change != "Все":
        pairs = pairs[pairs.change.eq(change)]
    names = {r.smiles: (r.name + " " + r.smiles).strip() for r in nodes.itertuples()}
    selected = st.selectbox("Вещество в паре", [None] + sorted(set(pairs.smiles_a) | set(pairs.smiles_b)),
                            format_func=lambda s: names.get(s, "Все"), key=key+"_item")
    if selected:
        pairs = pairs[pairs.smiles_a.eq(selected) | pairs.smiles_b.eq(selected)]
    first = ["smiles_a","smiles_b","value_a","value_b","delta","change","core","similarity","groups_a","groups_b"]
    if mode == ORDER_CHANGE:
        first = first[:5] + ["position","geometry","location","chain","branches"]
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

@st.cache_data(max_entries=3, show_spinner=False)
def _map_structures(data):
    from .saod_groups import structural_groups
    return structural_groups(data)


def _show_map(data, key):
    if not st.checkbox("Карта структурно родственных групп", key=key + "_map"):
        return
    columns = ["experimental_context_id", "valid_structure", "canonical_smiles", "record_id", "name"]
    if not set(columns).issubset(data.columns):
        st.info("Для карты повторите расчёт SAOD.")
        return
    with st.spinner("Поиск пересекающихся групп…"):
        members, nodes = _map_structures(data[columns])
    fields = dict(context="Контекст", rule="Правило", common="Общее", size="Структур",
                  smiles="SMILES", variation="Вариант", classes="Метки", count="Групп",
                  ids="ID записей", names="Названия", scope="Сопоставимость",
                  focused="Узких групп", reason="Структурный охват")
    keys = ["rule", "context", "common"]
    groups = members.drop_duplicates(keys).sort_values("size", ascending=False)
    covered = int(nodes["count"].gt(0).sum())
    st.write(f"Групп — {len(groups)}. В группах — {covered} из {len(nodes)} структур с учётом контекста.")
    st.caption("Показаны совпадения от двух структур в одном контексте, включая записи без свойства. "
               "Профиль ряда, ядро с одной точкой замены, насыщенный скелет алканов и моноалкенов "
               "или связность без стереометок. Неизвестная геометрия не подтверждает изомерию. "
               "H обозначает найденное исходное соединение без заместителя. "
               "Отсутствие группы не указывает на ошибку измерения. Карта не меняет оценку выбросов.")
    st.caption("Узкие группы фиксируют ядро и место замены. Меняется длина н-алкила или галоген. "
               "Совпадение меток само по себе не доказывает закономерность свойства.")
    if st.checkbox("Только узкие группы", key=key + "_focused"):
        groups = groups[groups.scope == "Один тип замены"]
        if groups.empty:
            st.info("Узких групп в этом контексте нет.")
    if not groups.empty:
        options = list(groups[keys + ["size", "scope"]].itertuples(index=False, name=None))
        chosen = st.selectbox("Группа", options, key=key + "_group",
                              format_func=lambda g: f"{g[0]} · {g[2]} · {g[3]} · {g[4]} · {g[1]}")
        selected = members[(members.rule == chosen[0]) & (members.context == chosen[1])
                           & (members.common == chosen[2])]
        st.dataframe(selected.drop(columns=keys + ["size"]).rename(columns=fields), hide_index=True)
        st.download_button("Скачать состав всех групп", members.rename(columns=fields).to_csv(
            index=False).encode("utf-8-sig"), "saod_groups.csv", "text/csv", key=key + "_csv")
    with st.expander(f"Охват по веществам · без группы — {len(nodes) - covered}"):
        st.dataframe(nodes.sort_values("count").rename(columns=fields), hide_index=True)
