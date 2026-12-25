// Takes the screenshots used in the documentation from a running platform with a finished demo.
// Usage: node e2e/screenshots.mjs BASE_URL EMAIL PASSWORD
import { mkdir } from "node:fs/promises";
import { chromium } from "@playwright/test";

const [base, email, password] = process.argv.slice(2);
const out = new URL("../../docs/screenshots/", import.meta.url).pathname;
await mkdir(out, { recursive: true });
const browser = await chromium.launch({ channel: "chrome", args: ["--no-sandbox"] });
const context = await browser.newContext({ baseURL: base, viewport: { width: 1360, height: 900 }, colorScheme: "light" });
const page = await context.newPage();
await page.goto("/sign-in");
await page.getByLabel("Email").fill(email);
await page.getByLabel("Password").fill(password);
await page.getByRole("button", { name: "Sign in", exact: true }).click();
await page.getByRole("heading", { name: "Projects", level: 1 }).waitFor();

const get = async (path) => (await context.request.get(`/api/v1${path}`)).json();
const project = (await get("/projects"))[0].id;
const [investigation] = await get(`/projects/${project}/investigations`);
const datasets = await get(`/projects/${project}/datasets`);
const models = await get(`/projects/${project}/models`);
const monitors = await get(`/projects/${project}/monitors`);
const root = `/projects/${project}`;
const pages = {
  overview: root,
  dataset: `${root}/datasets/${datasets.find((d) => /deployment/.test(d.name)).id}`,
  model: `${root}/models/${models.find((m) => m.kind === "recipe").id}`,
  forecast: `${root}/models/${models.find((m) => m.kind === "forecast").id}`,
  investigation: `${root}/investigations/${investigation.id}`,
  repairs: `${root}/investigations/${investigation.id}/repairs`,
  ...(monitors[0] ? { monitoring: `${root}/monitoring/${monitors[0].id}` } : {}),
};
for (const [name, path] of Object.entries(pages)) {
  await page.goto(path, { waitUntil: "networkidle" });
  await page.screenshot({ path: `${out}${name}.png`, fullPage: true });
}
await page.setViewportSize({ width: 390, height: 844 });
await page.goto(pages.investigation, { waitUntil: "networkidle" });
await page.screenshot({ path: `${out}investigation-phone.png` });
await browser.close();
