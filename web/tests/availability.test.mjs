import test from "node:test";
import assert from "node:assert/strict";
import { timeWindow } from "../lib/availability.ts";

test("Один и тот же час в любом браузере", () => {
  const span = timeWindow("2027-06-16", "18:00", "21:00", 0);
  assert.equal(new Date(span.from).toISOString(), "2027-06-16T15:00:00.000Z");
  assert.equal(new Date(span.to).toISOString(), "2027-06-16T18:00:00.000Z");
});

test("Нельзя выбрать пустой или прошедший интервал", () => {
  assert.throws(() => timeWindow("2027-06-16", "19:00", "19:00", 0), /позже/);
  assert.throws(() => timeWindow("2027-06-16", "19:00", "18:00", 0), /позже/);
  assert.throws(() => timeWindow("2027-06-16", "18:00", "19:00", Date.UTC(2028, 0)), /прошло/);
});

test("Свободный вечер по времени Екатеринбурга", () => {
  const span = timeWindow("2027-06-16", "18:00", "21:00", 0, "+05:00");
  assert.equal(new Date(span.from).toISOString(), "2027-06-16T13:00:00.000Z");
  assert.equal(new Date(span.to).toISOString(), "2027-06-16T16:00:00.000Z");
});
