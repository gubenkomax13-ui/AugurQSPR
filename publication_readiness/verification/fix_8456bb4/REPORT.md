# Исправление метаданных спектров и диагностики SVD

Основа 8456bb4, исправление 2928a51, локальный режим, Python 3.11.15, Streamlit 1.36.0, RDKit 2024.3.5, OMP_NUM_THREADS=1. В изолированной копии реального банка и кэша повторены прогоны из ../audit_e9919ea/REPORT.md. Вход alkanes.csv SHA-256 71d68b167a1bd6b68a0ca49c687c94674bdc4a5f0c7cefdc7caf2ce4de2d3423; индекс спектров 9638d8ccb2f9f47a776225f24b9e9973040695e828a29690fc43373c62df8af4; descriptor_lists.json 6a6f0c5837dd2a9fc174c5de98b288a1cfe3300f69d235c672a9d36b24e05d6f. Приложение ccef4fd1dd26ff6bfb75fc0e1062cfa4c4b6f81b94e1c9567dea015891b6a5a3, qspr_core.py 7e46d008f4ffb4252b684bf92c016a3cc7d9315c77bcda18475490270d0c8f28, descriptor_coverage_options.py a3b35778b0229b8eff4cc298c1de3dc7b8a335d1d5aca39e9690fbdf0adf91bf.

## AUD-E991-SPECTRAL-ROW-META

При построении X распознаются метаданные IR_ / Mass_, включая SPEC_-префикс, они сохраняются в match_info, а не входят в признаки. Истинные пользовательские признаки с похожим префиксом сохраняются. Регрессионный тест test_prefixed_spectral_metadata_remains_outside_feature_matrix в test_rc2_assembly_schema_repairs.py проверяет реальные значения X, состав строк и метаданные.

Повторный AppTest на реальных IR и Mass спектрах: 3 вещества; combined_fixed.csv содержит 1829 столбцов включая SMILES и цель, вместо 1857. Исключены 28 служебных полей, включая IR/Mass row_position, source_row, record_id и spectrum metadata. Все оставшиеся 1829 столбцов и значения точно совпали с исходным CSV; совпали строки и цель. SHA-256 нового CSV 71c1d3f97d93688034f6cf89d016f66019b4f1916638cf092f2be0af4e2322ab. Сопоставление compare_matrices.py / compare_matrices.log; реализация reproduce в real_combined.log.

Схемы и файлы сохранённых моделей не модифицируются. Проверка с искусственной исторической схемой содержащей SPEC_IR_row_position (check_legacy_schema.py, legacy_schema.log) показала явный отказ прогноза с именем отсутствующего признака; реальная архивная модель с этим столбцом в рамках проверки не загружалась. Модель, действительно обученная с таким служебным признаком, требует повторного обучения на исправленной матрице.

## AUD-E991-SVD-DIAG

Запрет SVD, подогнанного на всей когорте, сохранён. При наличии конечных SVD-компонент без доступных GRID/BIN/BAND по выбранному спектральному блоку интерфейс сообщает причину и предлагает выбрать признаки по спектру. Необнаруженные спектры не объявляются SVD-only только на основании настроек. Локализации RU/EN добавлены. Тесты test_exploratory_only_svd_is_distinguished_from_training_features и test_exploratory_svd_reports_actionable_reason проверяют граничные случаи и интерфейс.

Повторный AppTest с настоящими IR-спектрами (real_svd.log): выбран только SVD; матрица обучения не создана; предупреждение объясняет что SVD обучен на всём наборе и предлагает GRID/BIN/BAND; исключений нет. Эти прогоны использовали тестовую замену file_uploader; визуальный браузерный повтор не проводился.

Проверки: полный python -B -m unittest discover -s tests -v — 176 тестов OK (full.log); отдельно 6 тестов сборки OK, svd_only_diagnostic.py OK, повторные реальные расчёты, сравнение матриц, диагностика исторической схемы. Рабочие пользовательские изменения CHANGELOG.md, descriptor_lists.json и scripts/audit_functions.py не включены в коммит.
