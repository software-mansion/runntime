// Opens the demo, waits for the images, lets the video run, prints window.__demo.
// usage: node scripts/demo.mjs <url> <screenshot.png> [seconds]
import puppeteer from 'puppeteer-core';
const [url, shot, seconds = '6'] = process.argv.slice(2);
const browser = await puppeteer.launch({
  executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless: process.env.HEADED ? false : 'new',
  userDataDir: new URL('../.chrome-profile', import.meta.url).pathname,
  args: [
    '--enable-unsafe-webgpu',
    '--enable-features=WebGPU',
    '--use-angle=metal',
    '--use-fake-ui-for-media-stream',
    '--use-fake-device-for-media-stream',
    '--autoplay-policy=no-user-gesture-required',
    '--window-size=1400,1300',
    '--disable-background-timer-throttling',
    '--disable-renderer-backgrounding',
    '--disable-backgrounding-occluded-windows',
  ],
  defaultViewport: { width: 1400, height: 1300 },
});
const page = await browser.newPage();
page.on('console', (m) => {
  if (!m.text().includes('[vite]')) console.log(`[console.${m.type()}]`, m.text());
});
page.on('pageerror', (e) => console.log('[pageerror]', e.message));
await page.goto(url, { waitUntil: 'load' });
await page.waitForFunction(() => window.__demo?.ready || window.__demo?.error, {
  timeout: 120000,
  polling: 200,
});
await new Promise((r) => setTimeout(r, Number(seconds) * 1000));
const s = await page.evaluate(() => window.__demo);
const brief = (ds) =>
  ds.map(
    (d) =>
      `${d.label} ${d.score.toFixed(2)} [${[d.x, d.y, d.width, d.height].map((v) => Math.round(v)).join(',')}]`,
  );
console.log(
  JSON.stringify(
    {
      loadMs: s.loadMs,
      error: s.error,
      images: Object.fromEntries(
        Object.entries(s.images).map(([k, v]) => [
          k,
          { ms: v.ms, detections: brief(v.detections) },
        ]),
      ),
      video: { ...s.video, detections: brief(s.video.detections) },
      status: await page.evaluate(() => document.getElementById('status').textContent),
    },
    null,
    1,
  ),
);
if (shot) await page.screenshot({ path: shot, fullPage: true });
await browser.close();
