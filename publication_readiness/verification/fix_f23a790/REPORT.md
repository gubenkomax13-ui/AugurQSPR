# Исправления после аудита f23a790

В local-dev ff3d9d6 закрыты все семь AUD891. Два полных запуска прошли по 149 тестов. Реальные GFN1-xTB и GFN2-xTB и локальный AppTest проверены повторно. Ранее созданные таблицы с конфликтом имён требуют сверки с исходными целями. См. publication_readiness/verification/fix_f23a790/REPORT.md.

## Покрытие в tests/test_local_audit_89176f4.py

- AUD891-XTB-PREFIX — test_xtb_prefixed_target_preserved
- AUD891-XTB-OVERWRITE — test_xtb_output_collision_rejected
- AUD891-XTB-BUNDLE — test_xtb_bundle_excludes_target
- AUD891-QUANTILE — test_decimal_quantile_rank
- AUD891-CONSENSUS — test_failed_cv_member_excluded_from_consensus_statistics
- AUD891-LEVERAGE-LENGTH — test_leverage_length_checked_before_fit
- AUD891-UI-SESSION — test_session_model_launch_without_package_file

## Протокол

Windows, Python окружения augur-qspr, запуск из корня проекта, PYTHONPATH указывает на корень, OMP_NUM_THREADS=1, MKL_THREADING_LAYER=SEQUENTIAL. [Исходные данные и сценарии](../audit_89176f4/REPORT.md). Команда python -B -m unittest discover -s tests -v. [Первый запуск](full1.log) и [повтор](full2.log).

- [Расчёты 1](probes1.log) и [2](probes2.log) по probes.py исходного аудита. GFN1 и GFN2 для CCO и CC. Для xtb_reference сохраняется исходное имя. Напечатанная трассировка ValueError для xtb_energy_hartree ожидаема, исходный сценарий печатает перехваченное исключение.
- [Сборка 1](bundle1.log) и [2](bundle2.log) по bundle.py. CCO, CC, O с seed 1. Цели 123, 456, 789 сохранились отдельно от X. Три коллизии с именами расчётных полей отклонены до подмены. Потребуется переименовать конфликтующее поле. Нулевой вес исключает модель из статистик, при единственном участнике стандартное отклонение не определено. Проверка leverage выдаёт ValueError до обучения.
- [Ранги 1](rank1.log) и [2](rank2.log) по rank.py. В последних двух столбцах ожидаемый и полученный ранги. Все четыре совпали. Разбиение калибровки не менялось.
- [Текущая сессия 1](active1.log) и [2](active2.log) по session.py. Временный каталог пуст, LinearRegression загружена в сессию. Для CCCC получено 5.14490792289. Область применимости архивной модели не оценена. [Полная страница 1](ui1.log) и [2](ui2.log) по ui.py исходного аудита в отдельных каталогах. Проверены выбор модели из файла, запуск, повторный поиск и отказ при неверном SMILES. AppTest проверяет обработчики без браузерной отрисовки.
