/** Поиск с медленными ответами, ошибками и пустой выдачей. Только локальные данные. */
const assert = require("node:assert/strict");
const { chromium } = require("playwright");

async function smoke() {
  const url = "http://127.0.0.1:3219";
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH });
  try {
    for (const width of [390, 1280]) {
      const page = await browser.newPage({ viewport: { width, height: 900 }, locale: "ru-RU" });
      await page.context().addCookies([{ name: "eventmind_access", value: "fixture", url }]);
      const notice = "Точного совпадения нет. Условия встречи подходят, но тема может отличаться.";
      let release;
      const slow = new Promise(resolve => { release = resolve; });
      const errors = [];
      page.on("pageerror", e => errors.push(e.message));
      await page.route("**/bff/**", async route => {
        const { pathname, searchParams } = new URL(route.request().url());
        if (!pathname.endsWith("/events/nl-search")) return route.fulfill({ json: {} });
        const q = searchParams.get("q");
        if (q === "поздно") await slow;
        if (q === "сбой") return route.fulfill({ status: 503, json: {} });
        if (q === "пусто") return route.fulfill({ json: { results: [] } });
        return route.fulfill({ json: {
          relaxed: true, notice,
          results: [{ id: 1, title: q, description: "Доклад", labels: { topics: [] } }],
        } });
      });
      await page.goto(url + "/search", { waitUntil: "networkidle" });
      page.setDefaultTimeout(8000);
      const input = page.getByPlaceholder("Опишите, что ищете…");
      const submit = async q => {
        await input.fill(q);
        await page.getByRole("button", { name: "Найти" }).click();
      };
      await submit("первый");
      await page.getByText(notice).waitFor();
      await submit("сбой");
      await page.locator(".error").waitFor();
      assert.equal(await page.locator("article").count(), 0);
      const first = page.waitForRequest(r => r.url().includes("nl-search"));
      await submit("поздно");
      await first;
      await submit("пусто");
      await page.getByText(/Ничего не нашлось/).waitFor();
      release();
      await page.waitForLoadState("networkidle");
      assert.equal(await page.locator("article").count(), 0);
      assert.equal(await page.locator(".error").count(), 0);
      assert.deepEqual(errors, []);
      await page.close();
      console.log(width, "OK");
    }
  } finally {
    await browser.close();
  }
}

smoke().catch(err => { console.error(err); process.exitCode = 1; });
