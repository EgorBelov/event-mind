/** Один период с явным смещением. По умолчанию московское время. */
export function timeWindow(date: string, start: string, end: string, now = Date.now(), offset = "+03:00") {
  const from = date + "T" + start + ":00" + offset;
  const to = date + "T" + end + ":00" + offset;
  if (!Number.isFinite(Date.parse(from)) || !Number.isFinite(Date.parse(to)))
    throw new Error("Укажите дату, начало и конец свободного времени.");
  if (Date.parse(from) >= Date.parse(to))
    throw new Error("Время окончания должно быть позже начала.");
  if (Date.parse(to) <= now)
    throw new Error("Это время уже прошло. Выберите другой период.");
  return { from, to };
}
