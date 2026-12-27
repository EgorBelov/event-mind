import assert from "node:assert/strict";
import test from "node:test";
import { eventTime } from "../lib/eventTime.ts";

test("Дата без времени не превращается в полночь", () => {
  assert.equal(eventTime({ date: "2027-06-16", time_precision: "day" }),
    "2027-06-16 · время уточняется");
  assert.equal(eventTime({ date: "", time_precision: "unknown" }), "Дата уточняется");
});

test("Указанный интервал показывается в поясе организатора", () => {
  const start = { start_at: "2027-06-15T21:00:00Z", time_precision: "time", utc_offset_minutes: 180 };
  assert.equal(eventTime({ ...start, end_at: "2027-06-15T22:00:00Z" }),
    "2027-06-16 00:00 – 01:00 UTC+3");
  assert.equal(eventTime({ ...start, end_at: "2027-06-16T22:00:00Z" }),
    "2027-06-16 00:00 – 2027-06-17 01:00 UTC+3");
});
