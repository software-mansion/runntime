// Headless Chrome driver (the DevTools MCP browser was in use by another session).
// usage: node scripts/browse.mjs <url> <globalToWaitFor> [screenshot.png] [timeoutMs]
import puppeteer from 'puppeteer-core';

const [url, waitFor, shot, timeout = '180000'] = process.argv.slice(2);
const browser = await puppeteer.launch({
  executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless: process.env.HEADED ? false : 'new',
  userDataDir: new URL('../.chrome-profile', import.meta.url).pathname,
  args: [
    '--enable-unsafe-webgpu',
    '--enable-features=WebGPU',
    '--use-angle=metal',
    '--disable-background-timer-throttling',
    '--disable-renderer-backgrounding',
    '--disable-backgrounding-occluded-windows',
    '--use-fake-ui-for-media-stream',
    '--use-fake-device-for-media-stream',
    '--autoplay-policy=no-user-gesture-required',
    '--window-size=1400,1000',
  ],
  defaultViewport: { width: 1400, height: 1000 },
});
const page = await browser.newPage();
page.on('console', (m) => console.log(`[console.${m.type()}]`, m.text()));
page.on('pageerror', (e) => console.log('[pageerror]', e.message));
try {
  await page.goto(url, { waitUntil: 'load' });
  if (waitFor) {
    await page.waitForFunction(
      (k) => window[k] !== undefined,
      { timeout: Number(timeout), polling: 200 },
      waitFor,
    );
    console.log(JSON.stringify(await page.evaluate((k) => window[k], waitFor), null, 1));
  }
  if (process.env.EVAL) console.log(JSON.stringify(await page.evaluate(process.env.EVAL), null, 1));
} catch (e) {
  console.log('[driver error]', e.message);
  console.log(await page.evaluate(() => document.body.innerText).catch(() => ''));
}
if (shot) await page.screenshot({ path: shot, fullPage: true });
await browser.close();
