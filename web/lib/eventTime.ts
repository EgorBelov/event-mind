import type { EventTime } from "./types";

/** Местное время организатора независимо от часового пояса браузера. */
export function eventTime(event: EventTime): string {
  if (event.time_precision === "day") return event.date + " · время уточняется";
  if (!event.start_at) return event.date || "Дата уточняется";
  const offset = event.utc_offset_minutes ?? 0;
  const local = (value: string) =>
    new Date(Date.parse(value) + offset * 60000).toISOString().slice(0, 16).replace("T", " ");
  const start = local(event.start_at);
  const end = event.end_at && local(event.end_at);
  const interval = end && end.slice(0, 10) === start.slice(0, 10) ? end.slice(11) : end;
  const minutes = Math.abs(offset) % 60;
  const zone = "UTC" + (offset < 0 ? "−" : "+") + Math.floor(Math.abs(offset) / 60) +
    (minutes ? ":" + String(minutes).padStart(2, "0") : "");
  return start + (interval ? " – " + interval : "") + " " + zone;
}
