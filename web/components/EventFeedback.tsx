"use client";

import { useState } from "react";
import Link from "next/link";
import { eventTime } from "@/lib/eventTime";
import { api } from "@/lib/api";

const reasons = [
  ["time", "Неудобное время"],
  ["known", "Уже знаю материал"],
  ["hard", "Слишком сложно"],
  ["practice", "Хочу больше практики"],
  ["topic", "Не интересует тема"],
] as const;

export function EventFeedback({ id, feedId, moscow }: {
  id: number;
  feedId?: string;
  moscow?: boolean;
}) {
  const [canReplace, setCanReplace] = useState(false);
  const [result, setResult] = useState<Awaited<ReturnType<typeof api.replacement>>>();
  const [looking, setLooking] = useState(false);
  const alternative = result?.item;
  const [choosing, setChoosing] = useState(false);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const [chosen, setChosen] = useState<"like" | "save" | "hide" | null>(null);

  async function act(action: "like" | "save" | "hide" | "unhide", reason?: string) {
    if (pending) return;
    setError("");
    setPending(true);
    try {
      await api.interact(id, action, reason);
      setCanReplace(Boolean(action === "hide" && reason && feedId));
      setResult(undefined);
      setChosen(action === "unhide" ? null : action);
      setChoosing(false);
    } catch {
      setError("Не удалось сохранить выбор. Попробуйте ещё раз.");
    } finally {
      setPending(false);
    }
  }

  async function replace() {
    if (!feedId || pending || looking) return;
    setLooking(true);
    setError("");
    try {
      setResult(await api.replacement(id, feedId));
    } catch {
      setError("Не удалось подобрать замену. Встреча по-прежнему скрыта.");
    } finally {
      setLooking(false);
    }
  }

  return (
    <div aria-busy={pending || looking}>
      {choosing ? (
        <>
          <p>Почему хотите скрыть встречу? Ваши интересы останутся прежними.</p>
          <div className="row">
            {reasons.map(([key, title]) => (
              <button key={key} disabled={pending} onClick={() => act("hide", key)}>{title}</button>
            ))}
            <button disabled={pending} onClick={() => act("hide")}>Скрыть без причины</button>
            <button disabled={pending} onClick={() => { setChoosing(false); setError(""); }}>Отмена</button>
          </div>
        </>
      ) : chosen === "hide" ? (
        <div className="row">
          <span role="status">Больше не покажем эту встречу в ленте.</span>
          {canReplace && !result && (
            <button disabled={pending || looking} onClick={replace}>
              {looking ? "Ищем замену…" : "Подобрать замену"}
            </button>
          )}
          <button disabled={pending || looking} onClick={() => act("unhide")}>Отменить скрытие</button>
        </div>
      ) : (
        <div className="row">
          <button disabled={pending || chosen === "like"} onClick={() => act("like")}>
            👍 {chosen === "like" ? "Учтено" : "Нравится"}
          </button>
          <button disabled={pending || chosen === "save"} onClick={() => act("save")}>
            ⭐ {chosen === "save" ? "Сохранено" : "Сохранить"}
          </button>
          <button disabled={pending} onClick={() => { setChoosing(true); setError(""); }}>Скрыть</button>
        </div>
      )}
      {result && (
        <div role="status">
          <p>{result.detail}</p>
          {alternative && (
            <>
              <Link href={`/events/${alternative.event_id}?feed_id=${alternative.feed_id}`}>
                <strong>{alternative.title}</strong>
              </Link>
              <p>{[eventTime(alternative, moscow), alternative.labels.city, alternative.labels.format]
                .filter(Boolean).join(" · ")}</p>
              <p>{alternative.reasons[0]}</p>
              <EventFeedback key={alternative.feed_id} id={alternative.event_id} />
            </>
          )}
        </div>
      )}
      {error && <p role="alert" className="error">{error}</p>}
    </div>
  );
}
