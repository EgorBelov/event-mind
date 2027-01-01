"use client";

import { eventTime } from "@/lib/eventTime";
import Link from "next/link";
import { useRef, useState } from "react";
import { api, ApiError } from "@/lib/api";
import type { NlSearchResponse } from "@/lib/types";

export default function SearchPage() {
  const [q, setQ] = useState("");
  const [res, setRes] = useState<NlSearchResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const revision = useRef(0);
  const [busy, setBusy] = useState(false);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!q.trim()) return;
    const current = ++revision.current;
    setRes(null);
    setBusy(true);
    setError(null);
    try {
      const data = await api.nlSearch(q.trim(), 5);
      if (!Array.isArray(data?.results)) throw new Error();
      if (current === revision.current) setRes(data);
    } catch (err) {
      if (current === revision.current) {
        setError(err instanceof ApiError ? err.message : "Не удалось выполнить поиск. Попробуйте ещё раз.");
      }
    } finally {
      if (current === revision.current) setBusy(false);
    }
  }

  return (
    <main className="container">
      <h2 style={{ marginTop: 0 }}>Поиск по фразе</h2>
      <p className="notice">
        Например: «конференции по искусственному интеллекту с 3 по 10 июня в Москве» или «онлайн вебинары
        про Go».
      </p>
      <form onSubmit={submit} className="row" style={{ marginBottom: "1rem" }}>
        <input
          value={q}
          maxLength={500}
          onChange={(e) => {
            revision.current++;
            setQ(e.target.value);
            setRes(null);
            setError(null);
            setBusy(false);
          }}
          placeholder="Опишите, что ищете…"
          style={{ flex: 1, minWidth: 220 }}
        />
        <button className="primary" type="submit" disabled={busy}>
          {busy ? "Ищем…" : "Найти"}
        </button>
      </form>

      {error && <p className="error">{error}</p>}

      {res && res.relaxed && res.results.length > 0 && (
        <p className="notice">
          {res.notice || "Точного совпадения нет."}
        </p>
      )}
      {res && res.results.length === 0 && (
        <p className="notice">Ничего не нашлось. Попробуйте переформулировать.</p>
      )}

      {res?.results.map((ev) => (
        <article key={ev.id} className="card">
          <h3>
            <Link href={`/events/${ev.id}`}>{ev.title}</Link>
          </h3>
          <div className="meta">
            <span>📅 {eventTime(ev)}</span>
            {ev.labels.city && <span>📍 {ev.labels.city}</span>}
            {ev.labels.format && <span>💻 {ev.labels.format}</span>}
            {ev.labels.event_type && <span>🏷 {ev.labels.event_type}</span>}
          </div>
          <p style={{ margin: "0.4rem 0", color: "var(--muted)" }}>
            {(ev.summary ?? ev.description).slice(0, 220)}…
          </p>
          <div>
            {ev.labels.topics.slice(0, 6).map((t) => (
              <span key={t} className="tag">
                {t}
              </span>
            ))}
          </div>
        </article>
      ))}
    </main>
  );
}
