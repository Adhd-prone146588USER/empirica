import { defineConfig } from "@playwright/test";

const port = Number(process.env.E2E_PORT ?? 3200);
/** Set to test an application that is already running, such as the Docker Compose one. */
const running = process.env.E2E_BASE_URL;

/** Assumes the API and a worker are running. Builds and starts the web application itself. */
export default defineConfig({
  testDir: "e2e",
  timeout: 20 * 60_000,
  expect: { timeout: 30_000 },
  workers: 1,
  reporter: [["list"]],
  use: {
    baseURL: running ?? `http://127.0.0.1:${port}`,
    channel: "chrome",
    launchOptions: { args: ["--no-sandbox"] },
    viewport: { width: 1440, height: 900 },
    trace: "retain-on-failure",
    actionTimeout: 30_000,
  },
  webServer: running ? undefined : {
    command: "npm run build && npm run start",
    url: `http://127.0.0.1:${port}/sign-in`,
    env: { PORT: String(port), HOSTNAME: "127.0.0.1", NEXT_TELEMETRY_DISABLED: "1" },
    timeout: 5 * 60_000,
  },
});
