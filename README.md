# Практическая №2. RAG по корпоративным документам

Вариант 3 · Потрикеев Андрей

- [Отчёт](отчет.md)
- [Схема draw.io](architecture.drawio) · [PNG](architecture.png)
- [Учебные PDF и DOCX](demo/documents) · [Результаты проверки](results)

Для запуска нужны Docker Engine, Compose v2 и Python 3. Проиндексировать документы и прогнать оценку поиска можно одной командой.

```bash
bash scripts/check-docker.sh
```

Добавь `--generation` для проверки ответов с локальной Qwen. Команда для отдельного вопроса есть в разделе [«Docker — что поднялось»](отчет.md#4-docker--что-поднялось).
