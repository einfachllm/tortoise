// Renders each scene of index.html to MP4 (1080x1350, 30 fps) + a combined reel and a 2x PNG still per scene.
// Usage: node media/animations/render.js   (needs playwright + ffmpeg)
const { chromium } = require('playwright');
const { spawn, execFileSync } = require('child_process');
const path = require('path');
const DIR = __dirname, FPS = 30;
const NAMES = ['01-decode-journey', '02-token-generation-day1-vs-today', '03-prefill-32k', '04-sparkmodelbench', '05-today'];

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1080, height: 1350 } });
  for (let s = 1; s <= NAMES.length; s++) {
    await page.goto(`file://${path.join(DIR, 'index.html')}?scene=${s}&render=1`);
    const dur = await page.evaluate(() => sceneDur);
    const out = path.join(DIR, `${NAMES[s - 1]}.mp4`);
    const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(FPS), '-i', '-',
      '-c:v', 'libx264', '-preset', 'slow', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out]);
    const frames = Math.round(dur * FPS) + FPS / 2; // +0.5 s tail holding the faded-out last frame
    for (let f = 0; f < frames; f++) {
      await page.evaluate(t => renderAt(t), Math.min(f / FPS, dur));
      ff.stdin.write(await page.screenshot({ type: 'png' }));
    }
    ff.stdin.end();
    await new Promise(r => ff.on('close', r));
    console.log('wrote', out);
  }
  // 2x still PNG of each scene's final state
  const hi = await browser.newPage({ viewport: { width: 1080, height: 1350 }, deviceScaleFactor: 2 });
  for (let s = 1; s <= NAMES.length; s++) {
    await hi.goto(`file://${path.join(DIR, 'index.html')}?scene=${s}&render=1&still=1`);
    await hi.evaluate(() => renderAt(sceneDur - 0.5));
    await hi.screenshot({ path: path.join(DIR, `${NAMES[s - 1]}.png`) });
  }
  await browser.close();
  const list = path.join(DIR, '.concat.txt');
  require('fs').writeFileSync(list, NAMES.map(n => `file '${path.join(DIR, n + '.mp4')}'`).join('\n'));
  execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', list, '-c', 'copy', path.join(DIR, 'tortoise-reel.mp4')]);
  require('fs').unlinkSync(list);
  console.log('wrote tortoise-reel.mp4');
})();
