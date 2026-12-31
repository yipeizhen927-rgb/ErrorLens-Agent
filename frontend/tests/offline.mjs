import { chromium, expect } from "@playwright/test";
const browser = await chromium.launch({ channel: "chrome" });
try {
  const context = await browser.newContext({
    offline: true,
    hasTouch: true,
    viewport: { width: 390, height: 844 },
  });
  const page = await context.newPage();
  const errors = [],
    online = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("request", (r) => {
    if (/^https?:/.test(r.url())) online.push(r.url());
  });
  await page.goto(
    new URL("../../demo/光伏误差分析报告.html", import.meta.url).href,
  );
  const data = await page
    .locator("#report-data")
    .evaluate((el) => JSON.parse(el.textContent));
  expect(data.status).toBe("completed");
  expect(data.rankings[0].ranking).toHaveLength(10);
  await expect(page.locator(".jump").first()).toHaveCSS("opacity", "1");
  await expect(
    page.getByRole("heading", { name: "组间特征对比" }),
  ).toBeVisible();
  await page.locator(".rankrow .value").first().tap();
  await expect(page.locator(".page-title:visible")).toHaveText("样本详情");
  await expect(page.locator(".panel:visible")).toHaveCount(3);
  await expect(page.locator("#peer-table")).not.toContainText("支持样本");
  await page.getByRole("button", { name: "下一个" }).tap();
  await expect(page.locator(".intro:visible")).toContainText("PV11");
  await page.getByRole("button", { name: "上一个" }).tap();
  await expect(page.locator(".intro:visible")).toContainText("PV04");
  await page.locator("#peer").selectOption({ index: 1 });
  const id = await page.locator("#peer").inputValue();
  await expect(page.locator("#peer-table")).toContainText("辐照度（W/m²）");
  await page.locator("#peer-table .source-id").last().tap();
  await expect(page.locator(".sheet-grid thead")).toContainText(
    "irradiance_w_m2",
  );
  const source = data.source.find((row) => row.sample_id === id);
  await expect(page.locator(".target-row th")).toHaveText(String(source.line));
  await expect(page.locator(".target-row")).toContainText(source.raw.actual);
  await page.keyboard.press("Escape");
  await page.locator(".intro:visible .source-id").tap();
  await expect(page.locator(".target-row th")).toHaveText("5");
  await page.keyboard.press("Escape");
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBeTruthy();
  await page.locator("#back").click();
  await expect(page.locator(".page-title:visible")).toHaveText("发现异常");
  await expect(page.locator(".rankrow.sel")).toContainText("PV04");
  expect(errors).toEqual([]);
  expect(online).toEqual([]);
  console.log(
    "Offline mobile comparison and row lookup passed",
    id,
    source.line,
    data.sections,
  );
} finally {
  await browser.close();
}
