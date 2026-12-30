// "Change" open during a run (QC of PR 357). The app has a finished run; its answers are held back in stages, as a run
// in progress gives them: no results, the detector's, then done. One JSON line a stage.
const { chromium } = require('playwright');
(async () => {
  const at = process.argv[2], b = await chromium.launch(), p = await (await b.newContext()).newPage(), errors = [];
  let stage = 'none';
  p.on('pageerror', e => errors.push(String(e)));
  const hold = v => {
    if (stage !== 'done') v.state = 'run';
    if (stage === 'none') v.results = {};
    if (stage === 'half') delete v.results.instance;
    return v;
  };
  await p.route('**/studio/optimize/state*', async r => r.fulfill({ json: hold(await (await r.fetch()).json()) }));
  await p.addInitScript(() => { let o; Object.defineProperty(window, 'OPTIMIZE', { get: () => o, set: v => { v.view.state = 'run'; v.view.results = {}; delete v.view.groups; o = v; } }); });
  const n = a => p.locator(`[data-a^="${a}"]`).count();
  const say = async s => console.log(JSON.stringify({ stage: s, sizes: await n('size '), stop: await n('stop'), run: await n('run'), results: await n('type detector'),
    nano: await n('size Nano') ? await p.locator('[data-a="size Nano"]').getAttribute('aria-pressed') : null, errors }));
  await p.goto(at);
  await p.locator('[data-a=edit]').first().click();
  await p.locator('[data-a="size Nano"]').click();
  await say('none');
  stage = 'half'; await p.waitForSelector('[data-a="type detector"]', { timeout: 9000 }); await say('half');
  stage = 'done'; await p.waitForSelector('[data-a=stop]', { state: 'detached', timeout: 9000 }); await say('done');
  await p.locator('[data-a=edit]').first().click(); await say('again');
  await b.close();
})();
