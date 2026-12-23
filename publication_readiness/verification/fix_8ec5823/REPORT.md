
## Проверка BA86 на local-dev, 3599057

Закрыты девять дефектов BA86 на базе 8ec5823. Девять адресных тестов прошли, два полных прогона дали по 158 успешных тестов. Дважды проверены RDKit, GFN2-xTB и выбор модели через AppTest. Старые выгрузки автоматически не пересчитывались. Для исследований со склейкой RDKit и xTB из разных порядков строк следует заново собрать таблицу из исходных данных и сверить идентификаторы перед повторным обучением.

Отчёт и журналы в publication_readiness/verification/fix_8ec5823/REPORT.md.

### Что проверено

- BA86-JOIN-ORDER. Для CCO, CC, CCC, CCCC при обратном порядке xTB и одинаковых целях энергии сохранили соответствие исходным строкам. Для CCO получено −11.3933515791 Hartree.
- BA86-JOIN-TARGET. Конфликт целевых значений отклоняется.
- BA86-JOIN-MEDIAN. LEFT оставляет пропуски до обучения. После изменения контрольной строки заполненное значение в обучении осталось −11.39335158.
- BA86-JOIN-COUNTS. При непересекающихся исходных индексах LEFT сохраняет четыре строки, совпадений ноль. Перестановка позиций при неизменных ключах сама по себе не создаёт непересекающиеся данные.
- BA86-JOIN-IDS. Сохранены aa–dd и исходные индексы 10, 20, 30, 40.
- BA86-JOIN-CHARGE. Сохранены четыре записи диагностики RDKit MaxPartialCharge.
- BA86-METRIC-R2. При экстремальных масштабах R² остаётся 0.5 с точностью округления.
- BA86-CONSENSUS-ID. Повтор идентификатора отклоняется до усреднения.
- BA86-UI-LABEL. Имена файлов различают модели. При переключении A → B → B → A получены 5 → 50 → 50 → 5. Streamlit автоматически преобразовал смешанные типы n train для Arrow.

### Повторение

Windows, Python из .micromamba-root/envs/augur-qspr, PATH включает окружение, Library/bin и Scripts. Из корня проекта с PYTHONPATH равным корню, OMP_NUM_THREADS=1, MKL_THREADING_LAYER=SEQUENTIAL выполнить дважды следующие команды.

    python -B publication_readiness/verification/fix_8ec5823/real.py
    python -B publication_readiness/verification/fix_8ec5823/alg.py
    python -B publication_readiness/verification/audit_ba86062/stable_ui.py
    python -B -m unittest discover -s tests -v

Входы заданы в сценариях, seed расчёта 1. Для склейки используются функции приложения, извлечённые из исходника через AST. Интерфейс проверен через AppTest с повторным выполнением, без ручного браузерного прохода. Журналы real, alg, ui, full с номерами 1 и 2 соответствуют этим командам. Адресный запуск сохранён в target.log.

### SHA-256 сценариев

- real.py de63c07058cb7d5851339bc09fa29844768441d98c27707a2df7c7bc9dddb93d
- alg.py 2f8b341d887f190c9198ed958ad38f6afaca8d4a1af636d1dde44ca46f299c1d
- stable_ui.py 4fa048ae3d5dd805de58c1fdb54d7c2651e594225158e018982a1817f2d5c3b3
- test_local_ba86062.py 70b65febc0355d7e51e27185cad44af96791b234d385e86daded7acfe26813ac
