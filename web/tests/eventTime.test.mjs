import assert from "node:assert/strict";
import test from "node:test";
import { eventTime } from "../lib/eventTime.ts";

test("Дата без времени не превращается в полночь", () => {
  assert.equal(eventTime({ date: "2027-06-16", time_precision: "day" }),
    "16 июня 2027 г. · время уточняется");
  assert.equal(eventTime({ date: "", time_precision: "unknown" }), "Дата уточняется");
});

test("Указанный интервал показывается в поясе организатора", () => {
  const start = { start_at: "2027-06-15T21:00:00Z", time_precision: "time", utc_offset_minutes: 180 };
  assert.equal(eventTime({ ...start, end_at: "2027-06-15T22:00:00Z" }),
    "16 июня 2027 г., 00:00 – 01:00 мск");
  assert.equal(eventTime({ ...start, end_at: "2027-06-16T22:00:00Z" }),
    "16 июня 2027 г., 00:00 – 17 июня 2027 г., 01:00 мск");
});

test("В подборке по времени все встречи используют часы формы", () => {
  const event = { start_at: "2027-06-15T16:00:00Z", time_precision: "time", utc_offset_minutes: 600 };
  assert.equal(eventTime(event, true), "15 июня 2027 г., 19:00 мск");
});
