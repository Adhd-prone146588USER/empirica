import { expect, test, type Page } from "@playwright/test";
import { readFile } from "node:fs/promises";

const JOB = 12 * 60_000;
const region = (page: Page, name: string | RegExp) => page.getByRole("region", { name });
const tab = (page: Page, name: string) => page.getByRole("navigation", { name: "Project" }).getByRole("link", { name, exact: true }).click();
const errors: string[] = [];

test.beforeEach(({ page }) => {
  errors.length = 0;
  page.on("pageerror", (e) => errors.push(String(e)));
  // Failed requests are expected in some tests; script and policy errors never are.
  page.on("console", (m) => { if (m.type() === "error" && !/Failed to load resource/.test(m.text())) errors.push(m.text()); });
});
test.afterEach(() => expect(errors).toEqual([]));

async function register(page: Page) {
  const email = `e2e-${Date.now()}-${Math.floor(Math.random() * 1e6)}@example.com`;
  await page.goto("/");
  await expect(page).toHaveURL(/\/sign-in\?/);
  await page.getByRole("button", { name: "Create an account" }).click();
  await page.getByLabel("Email").fill(email);
  await page.getByLabel("Password").fill("correct horse battery");
  await page.getByRole("button", { name: "Create account" }).click();
  await expect(page.getByRole("heading", { name: "Projects", level: 1 })).toBeVisible();
  return email;
}

test("from an account to a verdict, a repair and a drift alert", async ({ page }) => {
  await test.step("register and create the demo project", async () => {
    await register(page);
    await expect(page.getByText("You have no projects yet.")).toBeVisible();
    await page.getByRole("button", { name: "Create demo project" }).click();
    await expect(page.getByRole("heading", { name: /Demo: loan defaults/ })).toBeVisible();
  });

  await test.step("explore a dataset", async () => {
    await tab(page, "Datasets");
    const row = page.getByRole("row", { name: /New loans \(deployment\)/ });
    await expect(row.getByText("Ready")).toBeVisible({ timeout: JOB });
    await row.getByRole("link").click();
    await expect(region(page, "Columns").getByRole("rowheader", { name: "applicant_age" })).toBeVisible();
    await region(page, "Target rate by group").getByLabel("Column").selectOption("debt_ratio");
    await expect(region(page, "Target rate by group").getByRole("table", { name: "Target rate by debt_ratio" })).toBeVisible();
    await expect(region(page, "Identity").getByText("SHA-256", { exact: true })).toBeVisible();
  });

  await test.step("open the model", async () => {
    await tab(page, "Models");
    const row = page.getByRole("row", { name: /Default model/ });
    await expect(row.getByText("Ready")).toBeVisible({ timeout: JOB });
    await row.getByRole("link").click();
    await expect(page.getByRole("img", { name: /area under the ROC curve/ })).toBeVisible();
    await expect(page.getByRole("img", { name: /calibration error/ })).toBeVisible();
    await page.getByRole("link", { name: "Investigate a failure" }).click();
  });

  await test.step("find failing slices and start", async () => {
    await page.getByLabel("Question").fill("Why does it fail on new loans?");
    await expect(page.getByLabel("Model", { exact: true })).not.toHaveValue("");
    await page.getByLabel("Deployment data").selectOption({ label: "New loans (deployment) v1" });
    await page.getByRole("button", { name: "Find failing slices" }).click();
    await expect(page.getByRole("heading", { name: "Failing slices" })).toBeVisible({ timeout: JOB });
    const first = page.getByRole("radio", { name: /debt_ratio/ }).first();
    await first.check();
    await page.getByRole("button", { name: "Test the causes" }).click();
    await expect(page.getByRole("progressbar")).toBeVisible();
  });

  await test.step("answer the measurement", async () => {
    await expect(page.getByRole("heading", { name: "Measurement needed" })).toBeVisible({ timeout: JOB });
    const download = page.waitForEvent("download");
    await page.getByRole("button", { name: "Download template" }).click();
    expect(await readFile(await (await download).path(), "utf8")).toMatch(/^row_id,/);

    // A wrong file is refused by the engine, and the investigation keeps waiting.
    await page.locator("#answer").setInputFiles({ name: "wrong.csv", mimeType: "text/csv", buffer: Buffer.from("row_id,defaulted\n1,0\n") });
    await page.getByRole("button", { name: "Upload answer" }).click();
    await expect(page.getByText("The last file was not accepted")).toBeVisible({ timeout: JOB });
    await page.getByRole("button", { name: "Use the demo answer" }).click();
  });

  await test.step("read the verdict", async () => {
    // More than one measurement may be asked for.
    const verdict = page.getByRole("heading", { name: "Verdict" });
    const demo = page.getByRole("button", { name: "Use the demo answer" });
    await expect(async () => {
      // The button may vanish between looking and clicking, because the page follows the job.
      if (await demo.isEnabled({ timeout: 500 }).catch(() => false)) await demo.click({ timeout: 2_000 }).catch(() => undefined);
      await expect(verdict).toBeVisible({ timeout: 2_000 });
    }).toPass({ timeout: JOB });
    await expect(region(page, "Verdict").getByText("Training labels are wrong")).toBeVisible();
    await expect(region(page, "Verdict").getByText("One cause is supported")).toBeVisible();
    await expect(region(page, "Record").getByText("Intact")).toBeVisible();
    await expect(region(page, "Predicted and observed").getByText(/misses by/).first()).toBeVisible();
  });

  await test.step("export the report", async () => {
    for (const [button, pattern] of [["Export report", /^# Investigation: Why does it fail/], ["Export JSON", /"verdict": "supported"/]] as const) {
      const download = page.waitForEvent("download");
      await page.getByRole("button", { name: button }).click();
      expect(await readFile(await (await download).path(), "utf8")).toMatch(pattern);
    }
  });

  await test.step("follow the lineage to an experiment", async () => {
    await region(page, "Lineage").getByRole("link", { name: /Label training rows again/ }).click();
    await expect(page.getByRole("heading", { name: "Label training rows again", level: 1 })).toBeVisible();
    await expect(region(page, "Provenance").getByText("Entry hash")).toBeVisible();
    await page.getByRole("navigation", { name: "Breadcrumb" }).getByRole("link", { name: /Why does it fail/ }).click();
  });

  await test.step("rank, verify and adopt a repair", async () => {
    await page.getByRole("link", { name: "Repairs", exact: true }).click();
    await page.getByRole("button", { name: "Rank the repairs" }).click();
    await page.getByRole("button", { name: "Verify Train the slice on deployment rows" }).click({ timeout: JOB });
    await expect(page.getByText("Accepted", { exact: true })).toBeVisible({ timeout: JOB });
    await expect(page.getByRole("heading", { name: "Change in error, by group" })).toBeVisible();
    await page.getByRole("button", { name: "Adopt as a new model version" }).click();
    await expect(page.getByText(/Repaired version, version 2/)).toBeVisible();
    await page.getByRole("link", { name: "Compare versions" }).click();
    await expect(region(page, "Metrics").getByText(/come from different data/)).toBeVisible();
  });

  await test.step("monitor two batches and see the drift alert", async () => {
    await tab(page, "Monitoring");
    await page.getByRole("link", { name: "New monitor" }).first().click();
    await page.getByLabel("Name").fill("Loans in use");
    await page.getByLabel("Model", { exact: true }).selectOption({ label: "Default model v2 (repaired version)" });
    await page.getByLabel("Reference data").selectOption({ label: "New loans (deployment) v1" });
    await page.getByRole("button", { name: "Create monitor" }).click();
    for (const batch of ["Batch: next month v1", "Batch: income shift v1"]) {
      await page.getByLabel("Add a batch").selectOption({ label: batch });
      await page.getByRole("button", { name: "Add batch" }).click();
      await expect(page.getByRole("row", { name: new RegExp(`^${batch}`) }).getByText("Ready")).toBeVisible({ timeout: JOB });
    }
    const alert = page.getByRole("row", { name: /annual_income_k has drifted/ });
    await expect(alert).toBeVisible();
    await expect(region(page, "Input drift").getByRole("row", { name: /annual_income_k/ }).getByText("Drifted")).toBeVisible();
    await alert.getByRole("button", { name: /Acknowledge/ }).click();
    await expect(alert.getByText(/Acknowledged/)).toBeVisible();
  });
});

test("an upload over 10 MB arrives whole, and bad files are caught", async ({ page }) => {
  await register(page);
  await page.getByLabel("Name").fill("Uploads");
  await page.getByRole("button", { name: "Create project" }).click();
  await tab(page, "Datasets");
  await page.getByRole("link", { name: "Upload dataset" }).first().click();
  await page.locator("#file").setInputFiles({ name: "notes.txt", mimeType: "text/plain", buffer: Buffer.from("x") });
  await expect(page.getByText(/Only .csv files are accepted/)).toBeVisible();

  const rows = 150_000;
  const body = Array.from({ length: rows }, (_, i) => `${i},${"v".repeat(70)}${i % 7},${i % 2}`).join("\n");
  await page.locator("#file").setInputFiles({ name: "large.csv", mimeType: "text/csv", buffer: Buffer.from(`id,text,label\n${body}\n`) });
  await page.getByLabel("Target column").selectOption("label");
  await page.getByRole("button", { name: "Upload dataset" }).click();
  await expect(region(page, "Identity").getByText("150,000")).toBeVisible({ timeout: JOB });

  // The engine's own validation is shown on the dataset.
  await tab(page, "Datasets");
  await page.getByRole("link", { name: "Upload dataset" }).click();
  await page.locator("#file").setInputFiles({ name: "large.csv", mimeType: "text/csv", buffer: Buffer.from("a,label\n1,x\n2,y\n3,z\n") });
  await expect(page.getByText(/becomes version 2/)).toBeVisible();
  await page.getByLabel("Target column").selectOption("label");
  await page.getByRole("button", { name: "Upload dataset" }).click();
  await expect(page.getByText(/must have exactly 2 values/)).toBeVisible({ timeout: JOB });
});

test("an expired session returns to the same page after signing in", async ({ page, context }) => {
  const email = await register(page);
  await page.goto("/settings");
  await expect(page.getByRole("heading", { name: "What this installation supports" })).toBeVisible();
  await page.getByLabel("Name for a new key").fill("nightly script");
  await page.getByRole("button", { name: "Create key" }).click();
  await expect(page.getByText(/It is not shown again/)).toBeVisible();
  await page.getByRole("button", { name: "Revoke nightly script" }).click();
  await page.getByRole("dialog").getByRole("button", { name: "Revoke key" }).click();
  await expect(page.getByText("Revoked", { exact: true })).toBeVisible();

  await context.clearCookies();
  await page.reload();
  await expect(page.getByText(/Your session has ended/)).toBeVisible();
  await page.getByLabel("Email").fill(email);
  await page.getByLabel("Password").fill("correct horse battery");
  await page.getByRole("button", { name: "Sign in", exact: true }).click();
  await expect(page).toHaveURL(/\/settings$/);
});

test("addresses that lead nowhere say so", async ({ page }) => {
  await register(page);
  expect((await page.goto("/no/such/page"))?.status()).toBe(404);
  await expect(page.getByRole("heading", { name: "There is no page at this address" })).toBeVisible();
  await page.goto("/projects/unknown");
  await expect(page.getByRole("alert").filter({ hasText: "Project not found." })).toBeVisible();
  await expect(page.getByText(/^Request/)).toBeVisible();
});
