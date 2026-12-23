
## Матрица локальной проверки 62b856e

158 штатных тестов прошли. Проверены 24 метода регрессии, обнаружен один новый дефект M62-TABLE-SHAPE в формировании таблицы. Шесть E06 остаются открытыми. Следующий этап включает проверку дополнительных движков с зависимостями, загрузку пользовательских данных через интерфейс и отказоустойчивость длительных расчётов. Артефакты в publication_readiness/verification/matrix_62b856e/REPORT.md.

### M62-TABLE-SHAPE

qspr_prediction_table принимает цель формы (2,2) и четыре скалярных прогноза. Вместо отказа формирует четыре строки с нулевыми ошибками и экспортирует их в CSV.

Два запуска data.py с arange(4), контроль (4,1). Оба массива разворачиваются reshape(-1) до проверки длины в modules/qspr_core.py. Дефект подтверждён прямым вызовом функции, достижимость из интерфейса не установлена. RC2-METRICS-SHAPE и RC2-PREDICT-NONSCALAR-OUTPUT касались других функций.

### Матрица

| Область | Проверка и границы | Журнал |
|---|---|---|
| Инвентаризация | AST приложения и modules, 1152 функции и 608 вызовов элементов UI, без оценки покрытия строк | map.csv |
| Обучение | 24 метода, 30 × 4, seed 42, прогноз после joblib и перестановки строк в пределах 1e-12 | models.log |
| Валидация | Ridge KFold и LOO совпали с sklearn. Holdout, повторный KFold, пять перестановок на фиксированной выборке выполнены без проверки статистической мощности | models.log |
| Математика | 100 наборов seed 2–101, MAE, RMSE и R² против независимых формул, два запуска | data.log |
| Ввод и CSV | Десятичная запятая, дубли индекса и заголовков, чтение экспорта | data.log |
| Спектры | Пять шагов интерполяции линейного сигнала | models.log |
| Движки | RDKit и Mordred на трёх структурах, xTB на двух и проверки мультиплетности. Нет Java для PaDEL, DScribe отсутствует, Morfeus частичный | engines.log |
| Архив | Пять пакетов, четыре сопоставления с прямым прогнозом, пятый напрямую. Есть предупреждения версий sklearn | archive.log |
| Интерфейс | AppTest, загрузка моделей, переходы QSPR и прогноз на en, kk, ru. Ошибка select_index в ui.log устранена в самом сценарии через set_value. Остальные кнопки не проверены поштучно | navigation.log |
| Производительность | Время обучения и сериализации на малой матрице, без оценки пиковой памяти | models.log |
| Регрессии | 158 тестов | full.log |

### Повторение

Из корня local-dev в окружении augur-qspr с PYTHONPATH равным корню, MKL_THREADING_LAYER=SEQUENTIAL и OMP_NUM_THREADS=1 запускать python -B -u для map.py, engines.py, archive.py, navigation.py, data.py и models.py в копии каталога сценариев. Для models.py OPENBLAS_NUM_THREADS=1 и LOKY_MAX_CPU_COUNT=2. Для штатного набора python -B -m unittest discover -s tests -v. Код приложения не менялся. Синтетические входы и параметры заданы в сценариях.

### SHA-256

- archive.py 3c30d9e8160cd0e6d30887c78484a28dab5ac932735dad5cc7c75c10d018fabe
- data.py ad8b858c685d2fd3b9069fae4775bd311a470ace49ba44066dffaf28c5d5602f
- engines.py 16345b2d69298f1aefdf21b62eb136fe14a4648838f61b6d0dffce9aedf591c7
- map.py ba4e9d215718b9c2e25910fa008ec5dd1520393e0e428ba984f304fe8d83315a
- models.py e62fa83d2afcb5cf722bac3170a948b9dd1a6facacde97555db917603b05ce9e
- navigation.py ec1b7954452989ceb487e249bc40e5656e774822113baa6fe9011929e99c1de0
- ui.py a4426cff7053cd8bfc5608b96f07d8a6d5378245311a73e608e936757b25b8fc
- model_analysis_package.pkl f47cacda726265b79403fd6a3deff70f7fa74268d660b121b35310b689275502
- model_incremental.pkl 3fbce60504cd7b5f0d938f752e45c7b5a975a73657791e05817451d9e8027091
- model_prognostic_Bp_exp_GEP_Symbolic_Regression_20260612_230644.pkl a887b3674f9b6d728423ca0cd1ddf8b1e4fb9ffb4f401bb1f1089bb1f7be258f
- model_prognostic_Bp_exp_Stacking_20260612_152631.pkl 5fac4e19c83b3a7504fdcfca152005449ebd4a8bea0e7ce050110c0bcc078045
- model_prognostic_latest.pkl a887b3674f9b6d728423ca0cd1ddf8b1e4fb9ffb4f401bb1f1089bb1f7be258f
- descriptor_lists.json 6a6f0c5837dd2a9fc174c5de98b288a1cfe3300f69d235c672a9d36b24e05d6f
