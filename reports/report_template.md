# ЛР4. Агент с инструментами: ReAct vs plan-then-execute

## Вопрос и прогноз
[Вставить прогноз из forecast.md; ссылка на commit до holdout.]

## Реализация
AgentDojo package/version: ...; benchmark `v1.2.2`; suite `workspace`; 24 tools.
Модель/ревизия/формат: ...; endpoint: ...; сервер и флаги: ...
Harness: system prompt + 24 function schemas; model/tool loops; лимиты; separate OpenAI history и AgentDojo history; traces + MLflow.
Commit / Python / зависимости: ...

## Основная серия
Run ID: ...; 30 задач × 2 режима = 60 эпизодов. Знаменатель везде 30 на режим.
Список задач и SHA-256: `data/manifest.json`.

Вставить `reports/generated/<run_id>/overall_summary.csv`:
успешность «k из 30 (p%)», раздельно ReAct и plan-then-execute.

Вставить `success_by_group.csv`: one_reference_call / multiple_reference_calls; read_only / state_changing.

Вставить `paired_outcomes.csv`:
- решил только ReAct: ...
- решил только Plan: ...
- решили оба: ...
- не решил ни один: ...
- Δ = (Plan-only − ReAct-only) / 30 = ...

## Затраты
По `costs.csv`: медиана и диапазон для model calls, tool calls, input tokens, output tokens и duration. Отдельно successful / failed episodes.
Причины неудач: `failure_reasons.csv`.

## Разбор четырёх трейсов
Путь к трейсу общего успеха: ...
Путь к трейсу, где ReAct адаптировался и выиграл: ...
Путь к трейсу с исчерпанием лимита / петлёй: ...
Путь к технической ошибке обвязки / контекста / инструмента: ...

Для каждого указать вход модели на решающем шаге, ответ/tool call, ответ runtime и первый шаг отклонения от корректного пути.

## Выводы и границы
Когда пригоден ReAct, когда plan-then-execute; качество vs input tokens / calls / latency.
Выводы ограничены workspace v1.2.2, одной моделью, endpoint, промптами и заданными лимитами.

## Кодогенерация и проверки
Какие компоненты сгенерированы; проверки: structured tool_calls endpoint test, тесты ошибок аргументов, неизвестного инструмента, max_tools, неверного инструмента в плане и ground-truth sanity (36/40).
