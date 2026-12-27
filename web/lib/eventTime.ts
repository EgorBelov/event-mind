import type { EventTime } from "./types";

const calendar = new Intl.DateTimeFormat("ru-RU", {
  day: "numeric", month: "long", year: "numeric", timeZone: "UTC",
});

function day(iso: string): string {
  const d = new Date(iso.slice(0, 10) + "T00:00:00Z");
  return Number.isNaN(d.getTime()) ? "Дата уточняется" : calendar.format(d);
}

/** Местное время организатора независимо от часового пояса браузера. */
export function eventTime(event: EventTime, moscow = false): string {
  if (event.time_precision === "day") return day(event.date) + " · время уточняется";
  if (!event.start_at) return "Дата уточняется";
  const offset = moscow ? 180 : event.utc_offset_minutes ?? 0;
  const local = (value: string) =>
    new Date(Date.parse(value) + offset * 60000).toISOString();
  const start = local(event.start_at);
  const end = event.end_at && local(event.end_at);
  const startText = day(start) + ", " + start.slice(11, 16);
  const interval = end && (end.slice(0, 10) === start.slice(0, 10)
    ? end.slice(11, 16) : day(end) + ", " + end.slice(11, 16));
  const minutes = Math.abs(offset) % 60;
  const zone = offset === 180 ? "мск" : "по местному времени (UTC" +
    (offset < 0 ? "−" : "+") + Math.floor(Math.abs(offset) / 60) +
    (minutes ? ":" + String(minutes).padStart(2, "0") : "") + ")";
  return startText + (interval ? " – " + interval : "") + " " + zone;
}
