/** Запуск против локальной сборки. Все обращения к серверу данных перехватываются. */
const assert = require("node:assert/strict");
const { chromium } = require("playwright");

async function smoke() {
  const url = "http://127.0.0.1:3219";
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH });
  try {
    for (const width of [390, 1280]) {
      const page = await browser.newPage({ viewport: { width, height: 900 }, locale: "ru-RU" });
      page.setDefaultTimeout(8000);
      await page.context().addCookies([{ name: "eventmind_access", value: "fixture", url }]);
      const weeks = [];
      const actions = [];
      const tasks = [];
      const replacements = [];
      const errors = [];
      page.on("pageerror", e => errors.push(e.message));
      await page.route("**/bff/**", route => {
        const request = route.request();
        const { pathname, searchParams } = new URL(request.url());
        if (pathname.endsWith("/recommendations/week")) {
          weeks.push(request.postDataJSON());
          if (weeks.length === 1) return route.fulfill({ json: {}, status: 503 });
          if (weeks.length === 3) return route.fulfill({
            json: { detail: "На это время встреч нет.", steps: [] },
          });
          return route.fulfill({ json: {
            detail: "На занятия уйдёт 120 мин. из 180 мин.",
            steps: ["Python", "Redis"].map((name, i) => ({
              title: "Занятие по " + name, reason: "В описании есть тема из вашего плана — " + name + ".",
              when: (14 + i) + ".07.2030, 18:00 – 19:00 по вашему времени (UTC+05:00)",
              location: "Онлайн", event_id: 8 + i, source_url: "https://example.org/program",
            })),
          } });
        }
        if (pathname.endsWith("/interactions")) {
          actions.push(request.postDataJSON());
          return route.fulfill({ json: {}, status: actions.length === 1 ? 503 : 200 });
        }
        if (pathname.endsWith("/recommendations/1/replacement")) {
          replacements.push(searchParams.get("feed_id"));
          if (replacements.length === 1) return route.fulfill({ json: {}, status: 503 });
          return route.fulfill({ json: {
            detail: "Ещё один вариант",
            item: {
              event_id: 2, feed_id: "b".repeat(24), title: "Встреча за час до практикума",
              labels: { format: "Онлайн" }, score: 7.65, reasons: ["Тема та же, а время другое."],
              time_precision: "time", start_at: "2030-07-14T15:00:00Z",
              end_at: "2030-07-14T16:00:00Z", utc_offset_minutes: 300,
            },
          } });
        }
        if (pathname.endsWith("/recommendations") || pathname.endsWith("/recommendations/task")) {
          const period = searchParams.get("available_from");
          const item = {
            event_id: 1, title: period ? "Вечерний практикум" : "Практикум",
            feed_id: "a".repeat(24), score: 9.75, format: "offline", city: "moscow",
            labels: { format: "Очно", city: "Москва", topics: ["Серверная разработка"] },
            topics: ["backend"], event_type: "workshop", reasons: ["В вашем городе — Москва"],
            description: "Практика с Python", date: "2030-07-14", time_precision: "time",
            start_at: "2030-07-14T16:00:00Z", end_at: "2030-07-14T18:00:00Z",
            utc_offset_minutes: 180,
          };
          if (pathname.endsWith("/recommendations/task")) {
            tasks.push([request.method(), request.postDataJSON(), period, [...searchParams.keys()]]);
            if (tasks.length === 1) return route.fulfill({ status: 503, json: {
              error: { message: "Подбор по задаче временно недоступен." }
            } });
            if (tasks.length === 2) return route.fulfill({ json: [] });
            item.title = "Разбор запросов";
            item.reasons = ["Описание встречи близко по смыслу к вашему запросу"];
          }
          return route.fulfill({ json: [item] });
        }
        return route.fulfill({ json: { is_empty: false } });
      });
      const click = name => page.getByRole("button", { name, exact: true }).click();
      await page.goto(url + "/feed");
      await page.getByText("Практикум", { exact: true }).waitFor();
      await page.locator('input[name="day"]').fill("2030-07-14");
      await click("Подобрать встречи");
      await page.getByText("Вечерний практикум", { exact: true }).waitFor();
      const text = await page.locator("body").innerText();
      assert.match(text, /19:00 – 21:00 мск/);
      assert.doesNotMatch(text, /moscow|offline|backend|workshop|9\.75|undefined|NaN/);
      await click("Скрыть");
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      await click("Отмена");
      assert.equal(actions.length, 0);
      await click("Скрыть");
      await click("Неудобное время");
      await page.getByText("Не удалось сохранить выбор.", { exact: false }).waitFor();
      await click("Неудобное время");
      await click("Подобрать замену");
      await page.getByText("Встреча по-прежнему скрыта.", { exact: false }).waitFor();
      await click("Подобрать замену");
      await page.getByText("Тема та же, а время другое.").waitFor();
      const link = page.getByRole("link", { name: "Встреча за час до практикума" });
      assert.equal(await link.getAttribute("href"), "/events/2?feed_id=" + "b".repeat(24));
      assert.deepEqual(replacements, ["a".repeat(24), "a".repeat(24)]);
      const after = await page.locator("body").innerText();
      assert.match(after, /18:00 – 19:00 мск/);
      assert.doesNotMatch(after, /7\.65|feed_id|replacement|undefined/);
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      await click("Отменить скрытие");
      await link.waitFor({ state: "detached" });
      await page.getByRole("button", { name: "Скрыть", exact: true }).waitFor();
      assert.deepEqual(actions.map(a => a.action), ["hide", "hide", "unhide"]);
      assert.equal(actions[1].reason, "time");
      assert.equal(actions[1].scope, "event");
      await click("Показать всю ленту");
      await page.getByText("Практикум", { exact: true }).waitFor();
      const goal = "Как ускорить поиск в больших таблицах";
      const field = page.getByLabel("Задача на этот раз");
      await field.fill(goal);
      await click("Подобрать встречи");
      await page.getByText("Подбор по задаче временно недоступен.").waitFor();
      await click("Обновить");
      await page.getByText("Близких по смыслу встреч", { exact: false }).waitFor();
      assert.deepEqual(tasks[0], ["POST", { task: goal, new_topic: false }, null, ["limit"]]);
      assert.deepEqual(tasks[1], tasks[0]);
      const fresh = page.getByLabel("Ищу новую тему");
      await fresh.check();
      await page.locator('input[name="day"]').fill("2030-07-14");
      await click("Подобрать встречи");
      await page.getByText("Разбор запросов", { exact: true }).waitFor();
      assert.equal(tasks[2][1].new_topic, true);
      assert.equal(tasks[2][2], "2030-07-14T18:00:00+03:00");
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      await click("Показать всю ленту");
      await page.getByText("Практикум", { exact: true }).waitFor();
      assert.equal(await field.inputValue(), "");
      assert.equal(await fresh.isChecked(), false);
      await page.getByRole("link", { name: "Моя неделя" }).click();
      await page.locator('input[name="skills"]').fill("Python, Redis");
      await page.locator('select[name="zone"]').selectOption("+05:00");
      await page.locator('input[name="day0"]').fill("2030-07-14");
      await click("Добавить период");
      await page.locator('input[name="day1"]').fill("2030-07-15");
      await click("Составить план");
      await page.locator("form .error").waitFor();
      await click("Составить план");
      await page.getByText("Занятие по Redis").waitFor();
      assert.equal(await page.locator("article").count(), 2);
      assert.equal(weeks[1].windows[1].start, "2030-07-15T18:00:00+05:00");
      assert.deepEqual(weeks[1].skills, ["Python", "Redis"]);
      assert.equal(weeks[1].break_minutes, 15);
      assert.equal(weeks[1].budget_minutes, 180);
      assert.doesNotMatch(await page.locator("body").innerText(), /event_id|skill_gaps|score|undefined/);
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      await page.getByRole("button", { name: "Убрать период" }).last().click();
      assert.equal(await page.locator("article").count(), 0);
      await click("Составить план");
      await page.getByText("На это время встреч нет.").waitFor();
      assert.equal(weeks[2].windows.length, 1);
      assert.deepEqual(errors, []);
      console.log("Пройдено", width);
      await page.close();
    }
  } finally {
    await browser.close();
  }
}
smoke().catch(e => { console.error(e); process.exitCode = 1; });
