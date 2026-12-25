# Как читать GraphLAM

Начните с [README](README.md) и [презентации](docs/LIBERO_policy.pdf). Для проверки чисел достаточно `python3 tools/check_results.py` из корня. Скрипт использует только стандартную библиотеку. Для анализа сохранённых результатов не требуется запускать обучение.

## От вопроса к коду

| Что проверить | Где смотреть |
|---|---|
| Обучение LAM с нуля и выбор 40k | [rgb.py](official/rgb.py), [rgb_queue.sh](official/rgb_queue.sh), [выбор по MLP Probe](results/stage1_selection.json) |
| Какие демонстрации входят в выборки | [prepare_views.py](official/prepare_views.py), [episodes.json](manifests/episodes.json) |
| Зрительные признаки, язык, загрузка IDM | [features.py](official/policy/features.py), функции vision, language, encoder |
| Актуальные метки z с интервалом 3 | [labels.py](official/policy_v2/labels.py), функция extract |
| Нормализация, дополнение команд на границах эпизодов | [data.py](official/policy_v2/data.py), функции prepare, commands, invert |
| Одна позиция для z и восемь для команд | [fit.py](official/policy_v2/fit.py), Policy.forward и [gpt.py](official/policy/gpt.py) |
| Реальные LR и перенос весов | [stage.py](official/policy_rgb/stage.py), train. Для вариантов B и D значение peak в первой группе оптимизатора меняется на 1e-4 после fit.optimizer |
| Direct BC | [config.py](official/policy_v2/config.py) и [fit.py](official/policy_v2/fit.py), ветка bc с 80k шагов |
| Выбор весов | [score.py](official/policy_rgb/score.py), select. Выбор только по validation, при равенстве сначала меньший шаг Stage III |
| Среда и критерий успеха | [starts.py](official/policy_v2/starts.py), [evaluate.py](official/policy_v2/evaluate.py), [адаптер LIBERO](official/policy/eval_libero_oneview.py) |
| Независимый пересчёт таблицы | [check_results.py](tools/check_results.py), [описание формата](docs/REPRODUCE.md) |

## Что не перепутать

- Актуальный запуск хранится в [results/lap.json](results/lap.json). Конфигурация B определена на seed 42. На 43 и 44 повторяется обучение политики, LAM остаётся общей.
- Имена каталогов исторические. В `policy/` есть ранний вариант с t + 1. В финальном эксперименте нужны общие энкодеры и симулятор из этого каталога, метки из `policy_v2/` и обучение LAP из `policy_rgb/`.
- `val` в логах оптимизатора обозначает ошибку на демонстрациях. Для выбора весов используется доля успехов в симуляторе на 200 отдельных стартах. Ошибки probes Stage I тоже не являются success rate.
- `10` в CSV соответствует LIBERO-Long. Индексы задач локальны для набора. Связывайте строки по набору, задаче и номеру старта внутри одного протокола. Одинаковый номер старта в val и test не означает одинаковое состояние.
- Исходные скрипты очередей содержат параметры конкретных запусков. Для новой репликации используйте [инструкцию](docs/REPRODUCE.md) и [replay.sh](official/replay.sh). Храните новые результаты отдельно от опубликованных.
