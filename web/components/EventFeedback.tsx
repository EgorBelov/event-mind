"use client";

import { useState } from "react";
import { api } from "@/lib/api";

const reasons = [
  ["time", "Неудобное время"],
  ["known", "Уже знаю материал"],
  ["hard", "Слишком сложно"],
  ["practice", "Хочу больше практики"],
  ["topic", "Не интересует тема"],
] as const;

export function EventFeedback({ id }: { id: number }) {
  const [choosing, setChoosing] = useState(false);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState(false);
  const [chosen, setChosen] = useState<"like" | "save" | "hide" | null>(null);

  async function act(action: "like" | "save" | "hide" | "unhide", reason?: string) {
    if (pending) return;
    setError(false);
    setPending(true);
    try {
      await api.interact(id, action, reason);
      setChosen(action === "unhide" ? null : action);
      setChoosing(false);
    } catch {
      setError(true);
    } finally {
      setPending(false);
    }
  }

  return (
    <div aria-busy={pending}>
      {choosing ? (
        <>
          <p>Почему хотите скрыть встречу? Ваши интересы останутся прежними.</p>
          <div className="row">
            {reasons.map(([key, title]) => (
              <button key={key} disabled={pending} onClick={() => act("hide", key)}>{title}</button>
            ))}
            <button disabled={pending} onClick={() => act("hide")}>Скрыть без причины</button>
            <button disabled={pending} onClick={() => { setChoosing(false); setError(false); }}>Отмена</button>
          </div>
        </>
      ) : chosen === "hide" ? (
        <div className="row">
          <span role="status">Больше не покажем эту встречу в ленте.</span>
          <button disabled={pending} onClick={() => act("unhide")}>Отменить скрытие</button>
        </div>
      ) : (
        <div className="row">
          <button disabled={pending || chosen === "like"} onClick={() => act("like")}>
            👍 {chosen === "like" ? "Учтено" : "Нравится"}
          </button>
          <button disabled={pending || chosen === "save"} onClick={() => act("save")}>
            ⭐ {chosen === "save" ? "Сохранено" : "Сохранить"}
          </button>
          <button disabled={pending} onClick={() => { setChoosing(true); setError(false); }}>Скрыть</button>
        </div>
      )}
      {error && <p role="alert" className="error">Не удалось сохранить выбор. Попробуйте ещё раз.</p>}
    </div>
  );
}
