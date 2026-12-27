"use client";

import { timeWindow } from "@/lib/availability";
import { eventTime } from "@/lib/eventTime";
import { EventFeedback } from "@/components/EventFeedback";
import Link from "next/link";
import { useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import type { Recommendation } from "@/lib/types";

export default function FeedPage() {
  const [items, setItems] = useState<Recommendation[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [needsProfile, setNeedsProfile] = useState(false);

  const [selected, setSelected] = useState<{ from: string; to: string }>();
  const [task, setTask] = useState("");
  const [newTopic, setNewTopic] = useState(false);
  const [busy, setBusy] = useState(false);
  const [validation, setValidation] = useState("");

  async function load(span?: { from: string; to: string }, goal = "", fresh = false) {
    setError(null);
    setValidation("");
    setBusy(true);
    setSelected(span);
    setTask(goal);
    setNewTopic(fresh);
    try {
      setItems(await api.recommendations(20, span, goal, fresh));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Не удалось загрузить ленту");
      setItems([]);
    } finally {
      setBusy(false);
    }
  }

  function applyFilters(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const data = new FormData(e.currentTarget);
    try {
      const goal = String(data.get("task")).trim();
      const day = String(data.get("day"));
      const fresh = data.has("fresh");
      if (fresh && !goal) {
        setValidation("Укажите новую тему в поле задачи.");
        return;
      }
      if (!goal && !day) {
        setValidation("Опишите задачу или выберите дату.");
        return;
      }
      const span = day ? timeWindow(day, String(data.get("begin")), String(data.get("end"))) : undefined;
      void load(span, goal, fresh);
    } catch (err) {
      setValidation(err instanceof Error ? err.message : "Проверьте время.");
    }
  }

  useEffect(() => {
    load();
    api
      .getUserProfile()
      .then((p) => setNeedsProfile(p.is_empty))
      .catch(() => undefined);
  }, []);

  if (items === null) return <main className="container">Загрузка ленты…</main>;

  return (
    <main className="container">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <h2 style={{ margin: "0 0 0.5rem" }}>Рекомендации</h2>
        <Link href="/feed/week" className="btn">Моя неделя</Link>
        <button disabled={busy} onClick={() => load(selected, task, newTopic)}>Обновить</button>
      </div>
      <form className="card" onSubmit={applyFilters} onReset={() => load()}>
        <h3 style={{ marginTop: 0 }}>Что хотите изучить?</h3>
        <label>
          Задача на этот раз
          <input name="task" type="text" maxLength={500} autoComplete="off"
            placeholder="Как ускорить поиск в больших таблицах" style={{ width: "100%" }} />
        </label>
        <p className="notice">
          Сравним задачу с описаниями встреч. Профиль останется прежним.
        </p>
        <label style={{ display: "flex", gap: "0.5rem", alignItems: "center", color: "inherit" }}>
          <input type="checkbox" name="fresh" style={{ width: "auto" }} />
          Ищу новую тему
        </label>
        <p className="notice">
          Если отметить этот пункт, на порядок встреч повлияет только задача.
          Темы, которые вы исключили, останутся скрытыми.
        </p>
        <strong>Когда вы свободны?</strong>
        <p className="notice">
          Дату можно пропустить. Если выберете дату, укажите время по Москве.
          Покажем встречи, которые полностью укладываются в этот период.
        </p>
        <div className="row">
          <label>Дата<input type="date" name="day" /></label>
          <label>С<input type="time" name="begin" defaultValue="18:00" required /></label>
          <label>До<input type="time" name="end" defaultValue="21:00" required /></label>
          <button type="submit" className="primary" disabled={busy}>Подобрать встречи</button>
          <button type="reset" disabled={busy}>Показать всю ленту</button>
        </div>
        {validation && <p className="error" role="alert">{validation}</p>}
      </form>
      {busy && <p role="status">Подбираем встречи…</p>}
      {task && !busy && !error && (
        <p className="notice" style={{ overflowWrap: "anywhere" }}>{newTopic ? "Новая тема" : "Ваша задача"} — {task}</p>
      )}
      {selected && !busy && !error && (
        <p className="notice">
          {new Date(selected.from).toLocaleDateString("ru-RU", {timeZone: "Europe/Moscow", day: "numeric", month: "long", year: "numeric"})},
          {" "}{selected.from.slice(11, 16)} – {selected.to.slice(11, 16)} мск.
          {" "}Встречи без точного расписания доступны в общей ленте.
        </p>
      )}
      {error && <p className="error">{error}</p>}
      {needsProfile && (
        <p className="notice">
          👋 Лента станет точнее, если рассказать о себе: в{" "}
          <Link href="/settings">настройках</Link> напишите пару фраз о том, чем
          занимаетесь и что интересно.
        </p>
      )}
      {items.length === 0 && !error && !busy && selected && !task && (
        <p className="notice">Подходящих встреч на это время нет. Попробуйте другую дату.</p>
      )}
      {items.length === 0 && !error && !busy && !task && !selected && (
        <p className="notice">
          Пока пусто. Настройте интересы в{" "}
          <Link href="/settings">настройках</Link> или воспользуйтесь{" "}
          <Link href="/search">поиском</Link>.
        </p>
      )}
      {items.length === 0 && !error && !busy && task && (
        <p className="notice">Близких по смыслу встреч пока нет. Попробуйте описать задачу иначе.</p>
      )}
      {!busy && items.map((it) => {
        return (
          <article key={it.feed_id + it.event_id} className="card">
            <h3>
              <Link href={`/events/${it.event_id}?feed_id=${it.feed_id}`}>{it.title}</Link>
            </h3>
            <div className="meta">
              <span>📅 {eventTime(it, Boolean(selected))}</span>
              {it.labels.city && <span>📍 {it.labels.city}</span>}
              {it.labels.format && <span>💻 {it.labels.format}</span>}
              {it.labels.event_type && <span>🏷 {it.labels.event_type}</span>}
            </div>
            {it.reasons?.length > 0 && <p style={{ margin: "0.5rem 0" }}>{it.reasons[0]}</p>}
            <p style={{ margin: "0.4rem 0", color: "var(--muted)" }}>
              {it.description.slice(0, 240)}
              {it.description.length > 240 ? "…" : ""}
            </p>
            <div>
              {it.labels.topics.slice(0, 6).map((t) => (
                <span key={t} className="tag">
                  {t}
                </span>
              ))}
            </div>
            <div className="row" style={{ marginTop: "0.7rem" }}>
              <EventFeedback id={it.event_id} feedId={it.feed_id} moscow={Boolean(selected)} />
              {it.source_url && (
                <a className="btn" href={it.source_url} target="_blank" rel="noreferrer">
                  Источник ↗
                </a>
              )}
            </div>
          </article>
        );
      })}
    </main>
  );
}
