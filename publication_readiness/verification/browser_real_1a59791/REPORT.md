## Проверка выбора состава в браузере на реальных данных — 1a59791

Изолированная копия локального приложения, localhost:18663. Вход — четыре вещества из файла «файлы для проб/153.xlsx», сохранены как alkanes.csv. Экспериментальные значения Bp exp использованы как в файле. Индекс и локальные дескрипторные кэши скопированы из проекта. Настройка спектров IR + Mass, фаза gas. IR взяты из NIST Chemistry WebBook, Mass из MoNA/MassBank, согласно метаданным локальных спектров. Сторонние сервисы отдельно не запрашивались.

Варианты в браузере показали молекулярные 4, IR 4, Mass 3, молекулярные + IR 4, молекулярные + Mass 3, IR + Mass 3, все три блока 3. Список варианта молекулярные + Mass включал CC, CC(C)C, CCCC и исключал CCC по отсутствию Mass. Собранная IR+Mass матрица содержала 3 строки и 1855 признаков, затем применён вариант Mass и собрана матрица из тех же 3 строк и 1978 признаков. Вариант молекулярных собрал 4 строки и 1436 признаков. Сохранённые CSV содержат дополнительно SMILES и Bp exp, поэтому имеют на две колонки больше. verify.py проверяет порядок SMILES и цели, а также выводит количество IR_GRID и Mass_GRID и SHA-256. Этан -88.6, пропан -42.1, изобутан -11.7, бутан -0.5. Отдельно матрица молекулярные + IR не пересобиралась, её число и состав были показаны в сравнении, численные признаки этого варианта не проверены.

Обнаружена неоднозначность настройки: на первом прогоне был выбран rdkit_fast, а после переключения варианта в двух последующих матрицах присутствовали 1226 Mordred-признаков. В двух независимых дополнительных AppTest сценариях значение descriptor_mode_radio_v2 до и после применения варианта осталось rdkit_fast. Причина расхождения браузерного запуска не установлена, поэтому новый дефект без повторного воспроизведения в реестр не внесён. Следует отдельно выяснить сохранение режима в браузере. Результаты не являются научным сравнением моделей.

Проверенные файлы и суммы SHA-256

- publication_readiness\verification\browser_real_1a59791\alkanes.csv 71d68b167a1bd6b68a0ca49c687c94674bdc4a5f0c7cefdc7caf2ce4de2d3423
- publication_readiness\verification\browser_real_1a59791\artifacts\descriptors_Bp_exp_3_2026-12-26_11-06-10_115_d6b6c3cf.csv 3de0cacf60c6b0b8951684792a6efd798ed1a452bdd59853db62ec6b3765d743
- publication_readiness\verification\browser_real_1a59791\artifacts\descriptors_Bp_exp_3_2026-12-26_11-08-04_493_dcfece72.csv 28c348fde970b03e00ed53eef3575e684dd8d9cfcbddb5cb040f0ba3eda8ffe8
- publication_readiness\verification\browser_real_1a59791\artifacts\descriptors_Bp_exp_4_2026-12-26_11-09-03_398_2ba20392.csv 7b93c8cb897286e0295c534f6fbd24aea9eb2471ac5c00f27adeaaf3a6a1a078
- publication_readiness\verification\browser_real_1a59791\artifacts\IR_Mass_spectral_descriptors_2026-12-26_11-06-06.csv 0c2cc6433c7861a9d9e49eadf39a34b35758a3b8c254bff6fdc99c463dd52538
- publication_readiness\verification\browser_real_1a59791\artifacts\Mass_spectral_descriptors_2026-12-26_11-08-02.csv 0987a9cb05e59a48991215a52b48dfe9b424cb7f6a71e9aff6efc4b2ee9ae601
