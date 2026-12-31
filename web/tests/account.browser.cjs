/** Только отдельная тестовая БД с тремя карточками _seed_events, без внешних отправок. */
const assert = require("node:assert/strict");
const { randomUUID } = require("node:crypto");
const { chromium } = require("playwright");

async function smoke() {
  assert.equal(process.env.EVENTMIND_ISOLATED_TEST, "1");
  const secret = process.env.API_SHARED_SECRET;
  assert.ok(secret);
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH });
  try {
    const page = await browser.newPage({ baseURL: "http://127.0.0.1:13001" });
    const chat_id = String(Date.now());
    const api = async (path, method = "GET", data) => {
      const result = await page.request.fetch("http://127.0.0.1:18083/api/v1/" + path, {
        method, data, headers: { "X-API-Key": secret }, maxRedirects: 0,
      });
      assert.ok(result.ok(), path + " " + result.status());
      return result.json();
    };
    await page.goto("/register", { waitUntil: "networkidle" });
    await page.fill("[type=email]", randomUUID() + "@example.com");
    await page.fill("[type=password]", randomUUID());
    await page.click("button[type=submit]");
    await page.waitForURL("**/feed");
    const save = page.getByRole("button", { name: /⭐ Сохранить/ });
    await save.first().waitFor();
    assert.equal(await save.count(), 3);
    const link = await page.request.post("/bff/api/v1/channels/telegram/link-token");
    await api("channels/telegram/confirm", "POST", { chat_id, token: (await link.json()).token });

    await save.first().click();
    await page.getByText("⭐ Сохранено").first().waitFor();
    const saved = () => api("bot/saved?chat_id=" + chat_id);
    const list = await saved();
    assert.equal(list.total, 1);
    const event = list.items[0];
    await api("bot/saved/" + event.id + "?chat_id=" + chat_id, "DELETE");
    assert.equal((await saved()).total, 0);
    await api("bot/interactions", "POST", { action: "save", event_id: event.id, chat_id });
    await page.goto("/saved");
    await page.getByText(event.title, { exact: true }).first().waitFor();
    const remove = page.getByRole("button", { name: /Убрать/ });
    await remove.click();
    await remove.waitFor({ state: "hidden" });
    assert.equal((await saved()).total, 0);

    for (const block of [true, false]) {
      await api("bot/profile", "PUT", {
        chat_id, about: "", interests: block ? ["frontend"] : ["backend"],
        anti_interests: block ? ["backend"] : [],
      });
      await page.goto("/feed");
      if (block) await page.getByText(/Пока пусто/).waitFor();
      else await save.first().waitFor();
      assert.equal(await save.count(), block ? 0 : 3);
    }

    await page.goto("/search", { waitUntil: "networkidle" });
    for (const term of ["Event", "несуществующаяфраза"]) {
      await page.getByPlaceholder(/Опишите/).fill(term);
      await page.getByRole("button", { name: "Найти" }).click();
      const cards = page.locator("article");
      if (term === "Event") await cards.first().waitFor();
      else await page.getByText(/Ничего не нашлось/).waitFor();
      assert.equal(await cards.count(), term === "Event" ? 3 : 0);
    }
    for (const route of ["/verify-email", "/reset-password"]) {
      console.log(route, (await page.goto(route)).status());
    }
  } finally {
    await browser.close();
  }
}

smoke().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
