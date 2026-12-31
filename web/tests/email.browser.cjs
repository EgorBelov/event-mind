/** Требует изолированные API, Next, обработчик писем и MailHog. Не печатает ссылки. */
const assert = require("node:assert/strict");
const { randomUUID } = require("node:crypto");
const { chromium } = require("playwright");

const site = "http://127.0.0.1:13001";
const email = randomUUID() + "@example.com";

async function letter(route) {
  for (let i = 0; i < 40; i++) {
    const response = await fetch("http://127.0.0.1:18025/api/v2/messages");
    for (const item of (await response.json()).items) {
      if (!item.Content.Headers.To.includes(email)) continue;
      const part = item.MIME.Parts[0];
      const text = Buffer.from(part.Body, "base64").toString();
      const url = text.match(/http:\/\/127\.0\.0\.1:13001\/[^\s]+#token=[\w-]+/g)
        ?.find(value => value.startsWith(site + route + "#token="));
      if (url) return url;
    }
    await new Promise(resolve => setTimeout(resolve, 500));
  }
  throw new Error("Письмо не пришло");
}

async function smoke() {
  assert.equal(process.env.EVENTMIND_ISOLATED_TEST, "1");
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH });
  try {
    const page = await browser.newPage({ baseURL: site });
    page.setDefaultTimeout(10000);
    const oldPass = randomUUID();
    const newPass = randomUUID();
    const submit = () => page.click("button[type=submit]");
    const status = text => page.getByText(text).first().waitFor();
    let exposed = false;
    page.on("request", r => {
      if (r.url().includes("?token=") || r.headers().referer?.includes("token=")) exposed = true;
    });
    await page.goto("/register", { waitUntil: "networkidle" });
    await page.fill("#email", email);
    await page.fill("#password", oldPass);
    await submit();
    await page.waitForURL("**/feed");
    const verify = await letter("/verify-email");
    await page.goto(verify);
    await submit();
    await status("Почта подтверждена.");
    const me = () => page.request.get("/bff/api/v1/auth/me");
    assert.equal((await (await me()).json()).email_verified, true);
    await page.goto("/login");
    await page.goto(verify);
    await submit();
    await status(/Ссылка больше не действует/);
    await page.goto("/login");
    await page.getByText("Забыли пароль?").click();
    await page.fill("#email", email);
    await submit();
    await status(/мы отправили письмо/);
    const reset = await letter("/reset-password");
    await page.goto(reset);
    await page.fill("#password", newPass);
    await page.fill("#repeat", oldPass);
    await submit();
    await status(/Пароли не совпадают/);
    await page.fill("#repeat", newPass);
    await submit();
    await status(/Пароль изменён/);
    assert.equal((await me()).status(), 401);
    await page.goto("/login", { waitUntil: "networkidle" });
    await page.fill("#email", email);
    await page.fill("#password", newPass);
    await submit();
    await page.waitForURL("**/feed");
    assert.equal((await me()).status(), 200);
    await page.goto(reset);
    await page.fill("#password", oldPass);
    await page.fill("#repeat", oldPass);
    await submit();
    await status(/Ссылка больше не действует/);
    await page.getByRole("button", { name: "Выйти" }).click();
    await page.waitForURL("**/login");
    assert.equal((await me()).status(), 401);
    assert.equal(exposed, false);
    console.log("Подтверждение, сброс, повтор, вход и выход проверены.");
  } finally {
    await browser.close();
  }
}

smoke().catch(error => {
  console.error(error.message.split("\n")[0].replace(/token=\S+/g, "…"));
  process.exitCode = 1;
});
