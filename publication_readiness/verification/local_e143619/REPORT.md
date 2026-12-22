# Проверка исправлений в локальной версии

В local-dev на 69bd1a3 закрыты 32 задачи LOCAL-* из проверки e143619. Все 24 ошибки выполнения устранены. Два полных прогона по 134 теста прошли без пропусков и падений. Проверены функции и тестовые адаптеры. Остаётся проверить интерфейс, реальные внешние расчёты и архивные модели с прежними схемами Ipc и xTB. Подробности в publication_readiness/verification/local_e143619/REPORT.md.

Исходный код e143619 совпадал по проверяемым модулям с 1f4a949. Перенесены тесты и совместимые изменения из dc6f101. Сохранены локальная фабрика моделей, GEP и группировка калибровки по структуре. Схемы Ipc и xTB учитывают версию вычисления. Пересчёт старых моделей и научный бенчмарк не выполнялись.

Окружение Windows, Python 3.11.15, sklearn 1.5.1, NumPy 1.26.4, pandas 2.2.2, RDKit 2024.03.5, MKL_THREADING_LAYER=SEQUENTIAL. Команда из корня проекта — `.micromamba-root/envs/augur-qspr/python.exe -B -m unittest discover -s tests -v`. Входы и параметры заданы в тестах. [Прогон 1](final1.log) и [прогон 2](final2.log).

## Проверки 32 исправлений

| Задача | Тест, дважды прошёл |
|---|---|
| LOCAL-PREDICT-3D-ROW-ORDER | test_adapter_aligns_rows_preserves_successes_and_uses_the_profile |
| LOCAL-DSCRIBE-COULOMB-WRONG-SHAPE | test_dscribe_rejects_malformed_spectrum_and_empty_system |
| LOCAL-3D-PROFILE-SETTINGS-AS-FEATURES | test_feature_discovery_excludes_run_metadata_and_infinity_only |
| LOCAL-3D-NONFINITE-ONLY-FEATURE-COLUMNS | test_feature_discovery_excludes_nonfinite_only_columns |
| LOCAL-MORFEUS-GEOMETRY-COORDINATE-COUNT | test_morfeus_reports_partial_calculations_and_never_shifts_targets |
| LOCAL-3D-UFF-NONCONVERGENCE | test_real_uff_nonconvergence_is_visible_in_both_adapters |
| LOCAL-REPEATED-HOLDOUT-DOUBLE-STATUS | test_repeated_holdout_has_one_status_per_trial_and_reports_coverage |
| LOCAL-MECHANISM-IMPORTANCE-DIRECTION | test_global_importance_is_not_a_direction_of_effect |
| LOCAL-IMPORTANCE-NONFINITE-NORMALIZER | test_invalid_importance_cannot_normalize_other_descriptors |
| LOCAL-IMPORTANCE-REFIT-CHANGES-SCALER | test_refit_preserves_the_supplied_scaler_specification |
| LOCAL-LEARNING-CURVE-FALSE-PLATEAU | test_curve_only_calls_a_plateau_when_supported |
| LOCAL-CV-PARAMETER-CANDIDATE-SUBSTITUTION | test_grid_never_invents_unrequested_pls_or_knn_parameter |
| LOCAL-AUTO-IMPUTER-FEATURE-IDENTITY | test_imputer_preserves_feature_identity_for_selector |
| LOCAL-AUTO-NESTED-FOLD-SIZE | test_nested_validation_adapts_to_outer_training_size |
| LOCAL-SELECTOR-UNKNOWN-METHOD | test_selector_validates_choice_and_prediction_schema |
| LOCAL-AD-SAVED-LEVERAGE-THRESHOLD | test_ad_range_and_saved_leverage_agree_with_live_estimator |
| LOCAL-PREDICTION-CONSENSUS-NONFINITE | test_prediction_consensus_rejects_nonfinite_and_reports_equal_fallback |
| LOCAL-BANK-TAUTOMER-ALIAS | test_tautomer_cache_requires_canonical_identity_and_success |
| LOCAL-XTB-ENSEMBLE-CONFORMER-FAILURE | test_xTB_conformer_failures_and_settings_are_recorded |
| LOCAL-XTB-EMPTY-MOLECULE-VALIDATOR | test_xTB_rejects_bad_charge_spin_and_bad_orbital_data |
| LOCAL-XTB-PROPERTY-SAMPLING-ROW-IDENTITY | test_xTB_sampling_is_positional_with_duplicate_index |
| LOCAL-BANK-TARGET-ORDER | test_target_join_metrics_and_error_summary |
| LOCAL-MECHANISM-RAW-SCALER | test_raw_equation_reproduces_fitted_prediction_across_scaler_options |
| LOCAL-MECHANISM-NUMPY-RANGES | test_numpy_feature_names_keep_observed_range |
| LOCAL-SAOD-MISSING-INJECTED | test_saod_counts_unscored_injections_and_rejects_duplicate_scores |
| LOCAL-MONA-NEGATIVE-MZ | test_spectrum_and_pca_preserve_physical_or_row_identity |
| LOCAL-SPECTRAL-DECIMAL-CSV | test_decimal_comma_import |
| LOCAL-SPECTRAL-DUPLICATE-GRID-NAME | test_fractional_grid_names_and_duplicate_axes |
| LOCAL-JCAMP-EXPONENT | test_jcamp_uncompressed_tables_and_metadata_boundaries |
| LOCAL-BOOTSTRAP-OOB-ATOMIC-STATUS | test_bootstrap_trial_has_one_status_and_respects_text_identifiers |
| LOCAL-METHODOLOGY-STRESS-LABEL | test_methodology_preserves_missing_values_and_labels_stress_test |
| LOCAL-YRAND-COVERAGE-COMPARABILITY | test_y_randomization_requires_full_coverage_of_all_trials |

## Ошибки выполнения

Четыре модуля не загружались из-за отсутствия descriptor_project и rc2_prediction_policy. Среди остальных двадцати случаев шесть относятся к разным входам одного теста обучения. Добавлены проверки схемы, индексов и размеров до обучения, защита от прогноза без данных, контроль разбиений OOF, обработка неудачной калибровки консенсуса и текстовых ID. Восстановлены диагностика PaDEL и зарядов, спектральная предобработка внутри обучающей выборки, загрузка старых сеток и обработка некорректных списков пиков. Исправлены обработка отключённого масштабирования и политика цензурированных измерений. Все соответствующие модули и сценарии выполняются в обоих прогонах.

| Строка [исходного журнала](../cross_1f4a949/1f4a949.log) | Сценарий или модуль | Исходное исключение |
|---|---|---|
| 161 | test_rc2_artifact_repairs | ImportError |
| 176 | test_rc2_assembly_schema_repairs | ImportError |
| 191 | test_prediction_disallows_no_evidence_or_wrong_model_output_shape | AttributeError |
| 200 | test_grouped_permutation_requires_at_least_two_rows | AttributeError |
| 219 | test_stress_test_preserves_text_ids_and_checks_input_before_fitting | ValueError |
| 234 | test_rc2_numeric_and_row_integrity | ImportError |
| 249 | test_constant_r2_is_undefined_and_empty_seed_list_is_diagnosed | KeyError |
| 265 | test_padel_dependency_status_is_machine_readable | IndexError |
| 274 | test_training_rejects_invalid_selection_or_schema_before_fitting | NameError |
| 285 | test_training_rejects_invalid_selection_or_schema_before_fitting | IndexError |
| 296 | test_training_rejects_invalid_selection_or_schema_before_fitting | NameError |
| 307 | test_training_rejects_invalid_selection_or_schema_before_fitting | NameError |
| 318 | test_training_rejects_invalid_selection_or_schema_before_fitting | NameError |
| 329 | test_training_rejects_invalid_selection_or_schema_before_fitting | NameError |
| 341 | test_rc2_prediction_policy | ImportError |
| 356 | test_charge_diagnostics_are_explicit_and_unambiguous | AttributeError |
| 365 | test_failed_oof_does_not_fall_back_to_equal_weights | ValueError |
| 379 | test_quality_conversion_and_replicate_identity | ValueError |
| 393 | test_validation_checks_dimensions_before_fitting | AttributeError |
| 402 | test_raw_equation_reproduces_fitted_prediction_across_scaler_options | TypeError |
| 414 | test_spectral_svd_imputes_from_the_training_partition | TypeError |
| 423 | test_msp_and_mixed_mona_peak_lists | ValueError |
| 453 | test_processed_loader_preserves_conflicts_for_the_versioned_grid | TypeError |
| 462 | test_oof_rejects_overlapping_and_incomplete_partitions | AttributeError |
