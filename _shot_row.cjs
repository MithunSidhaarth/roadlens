const puppeteer = require('puppeteer-core');
(async () => {
  const b = await puppeteer.launch({ executablePath: '/usr/bin/google-chrome',
    args: ['--no-sandbox','--disable-dev-shm-usage','--use-gl=swiftshader'] });
  const p = await b.newPage();
  await p.setViewport({ width: 1440, height: 900, deviceScaleFactor: 2 });
  await p.goto('https://roadlens-app.vercel.app/', { waitUntil: 'networkidle2', timeout: 60000 });
  await new Promise(r => setTimeout(r, 2000));
  const val = await p.$eval('#mAPval', e => e.textContent);
  console.log('mAPval text =', JSON.stringify(val));
  const box = await p.evaluate(() => {
    const span = document.getElementById('mAPval');
    const tr = span.closest('tr');
    const tbl = tr.closest('table');
    tr.scrollIntoView({ block: 'center' });
    const r = tr.getBoundingClientRect(), t = tbl.getBoundingClientRect();
    const y = window.scrollY, x = window.scrollX;
    return { row: { x: t.left + x, y: r.top + y - 8, width: t.width, height: r.height + 16 },
             table: { x: t.left + x, y: t.top + y, width: t.width, height: t.height } };
  });
  console.log(JSON.stringify(box));
  await p.screenshot({ path: '/downloads/live_row.png', clip: box.row, captureBeyondViewport: true });
  await p.screenshot({ path: '/downloads/live_table.png', clip: box.table, captureBeyondViewport: true });
  await p.screenshot({ path: '/downloads/live_landing_1440.png', fullPage: true });
  await b.close();
})().catch(e => { console.error('ERR', e.message); process.exit(1); });
