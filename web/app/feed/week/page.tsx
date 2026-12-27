"use client";

import Link from "next/link";
import { useRef, useState } from "react";
import { api, ApiError } from "@/lib/api";
import { timeWindow } from "@/lib/availability";
import type { WeekResponse } from "@/lib/types";

const zones = [
  "Калининград", "Москва", "Самара", "Екатеринбург", "Омск", "Новосибирск",
  "Иркутск", "Якутск", "Владивосток", "Магадан", "Камчатка",
];

export default function WeekPage() {
  const nextId = useRef(1);
  const [periods, setPeriods] = useState([0]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<WeekResponse>();
  function resetResult() {
    setError("");
    setResult(undefined);
  }
  async function submit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy) return;
    resetResult();
    const data = new FormData(event.currentTarget);
    const field = (name: string) => String(data.get(name) ?? "");
    try {
      const now = Date.now();
      const windows = periods.map(id => {
        const { from, to } = timeWindow(
          field("day" + id), field("begin" + id), field("end" + id), now, field("zone")
        );
        return { start: from, end: to };
      });
      const skills = field("skills").split(",").map(s => s.trim()).filter(Boolean);
      if (skills.length > 8 || skills.some(s => s.length > 64))
        throw new Error("Укажите до восьми тем, не длиннее 64 знаков каждая.");
      setBusy(true);
      const plan = await api.week({
        windows, skills, budget_minutes: Number(field("budget")), break_minutes: Number(field("break")),
      });
      setResult(plan);
    } catch (e) {
      setError(e instanceof ApiError || (e instanceof Error && !(e instanceof TypeError) && /[а-я]/i.test(e.message))
        ? e.message : "Не удалось составить план. Попробуйте ещё раз.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="container">
      <Link href="/feed">← К рекомендациям</Link>
      <h2>Моя неделя</h2>
      <p>Подберём одну или две встречи по вашим целям. Расписание и темы останутся только в этой форме.</p>
      <form className="card" onSubmit={submit} onChange={resetResult}>
        <fieldset disabled={busy} style={{ border: 0, padding: 0, margin: 0, minWidth: 0 }}>
          <label>Что хотите изучить?
            <input name="skills" placeholder="Например, Python, базы данных" />
          </label>
          <p className="notice">Перечислите темы через запятую или оставьте поле пустым,
            чтобы использовать цели из <Link href="/settings">профиля</Link>.</p>
          <div className="row">
            <label>Всего минут на занятия
              <input type="number" name="budget" defaultValue="180" required min="1" max="10080" />
            </label>
            <label>Минут на перерыв или дорогу
              <input type="number" name="break" defaultValue="15" required min="0" max="1440" />
            </label>
          </div>
          <label>Часовой пояс
            <select name="zone" defaultValue="+03:00">
              {zones.map((city, i) => <option key={city} value={"+" + String(i + 2).padStart(2, "0") + ":00"}>
                {city} {i === 1 ? "(мск)" : i === 0 ? "(мск − 1 ч)" : `(мск + ${i - 1} ч)`}
              </option>)}
            </select>
          </label>
          <h3 style={{ marginTop: "1.25rem" }}>Когда вы свободны?</h3>
          <p className="notice">Выберите до семи периодов в пределах семи дней. Перерыв между встречами не входит во время занятий.</p>
          {periods.map(id => (
            <div className="row" key={id}>
              <label>Дата<input type="date" name={"day" + id} required /></label>
              <label>С<input type="time" name={"begin" + id} defaultValue="18:00" required /></label>
              <label>До<input type="time" name={"end" + id} defaultValue="21:00" required /></label>
              {periods.length > 1 && <button type="button" onClick={() => {
                setPeriods(periods.filter(n => n !== id));
                resetResult();
              }}>Убрать период</button>}
            </div>
          ))}
          <div className="row" style={{ marginTop: "1rem" }}>
            {periods.length < 7 && <button type="button" onClick={() => {
              setPeriods([...periods, nextId.current++]);
              resetResult();
            }}>Добавить период</button>}
            <button type="submit" className="primary">{busy ? "Подбираем встречи…" : "Составить план"}</button>
          </div>
        </fieldset>
        {error && <p className="error" role="alert">{error}</p>}
      </form>
      <section aria-live="polite">
        {result && <>
          <h3>{result.steps.length ? "План на неделю" : "Попробуйте другие условия"}</h3>
          <p>{result.detail}</p>
          {result.steps.map(step => (
            <article key={step.event_id} className="card">
              <strong>{step.when}</strong>
              <h3><Link href={`/events/${step.event_id}`}>{step.title}</Link></h3>
              <div className="meta">{step.location}</div>
              <p>{step.reason}</p>
              {step.source_url && <a href={step.source_url} target="_blank" rel="noreferrer">У организатора ↗</a>}
            </article>
          ))}
          <Link href="/feed">Посмотреть общую ленту</Link>
        </>}
      </section>
    </main>
  );
}
