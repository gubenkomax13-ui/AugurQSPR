from streamlit.testing.v1 import AppTest


def app():
    import pandas as pd
    from modules.saod_analog_ui import show
    data = pd.DataFrame(dict(canonical_smiles=["c1ccccc1", "Fc1ccccc1", "Clc1ccccc1", "C"],
                             name=["a","b","c","d"], record_id=list("abcd"),
                             valid_structure=True, experimental_context_id="ctx"))
    show({"processed": data}, "test")


at = AppTest.from_function(app, default_timeout=60).run()
at.checkbox[0].check().run()
assert not at.exception and len(at.dataframe[0].value) == 3
assert at.dataframe[1].value.iloc[0]["Групп"] == 0
at.checkbox(key="test_focused").check().run()
assert not at.exception and set(at.dataframe[0].value["Вариант"]) == {"*F","*Cl"}
print("UI PASS")
