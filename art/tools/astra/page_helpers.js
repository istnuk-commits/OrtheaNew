// Helpers for making pictures with Astra (ChatGPT) in the built-in browser and capturing them.
// Paste the whole file into javascript_tool once per page load. Measure the capture scale first
// (see README.md) and set FRAME_W/FRAME_H to the screenshot frame and CSS_W/CSS_H to the pane's CSS size.
(() => {
  const FRAME_W = 800, FRAME_H = 600;   // screenshot frame in pixels (1 December 2026: 800 x 600)
  const CSS_W = 1024, CSS_H = 768;      // browser pane in CSS pixels (1 December 2026: 1024 x 768 at 1.25)
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  let c = document.getElementById('__ov');
  if (!c) { c = document.createElement('canvas'); c.id = '__ov'; document.body.appendChild(c); }
  c.width = FRAME_W; c.height = FRAME_H;   // one canvas pixel = one captured pixel
  c.setAttribute('style', `position: fixed; left: 0px; top: 0px; width: ${CSS_W}px; height: ${CSS_H}px; z-index: 2147483647; background: rgb(255, 0, 255); display: none;`);
  window.__imgs = window.__imgs || {}; window.__blobs = window.__blobs || {}; window.__oldGen = window.__oldGen || [];

  // load an image URL (or blob URL) under a key
  window.__load = (key, url) => new Promise((res, rej) => { const i = new Image(); i.crossOrigin = 'anonymous'; i.onload = () => { window.__imgs[key] = i; res({w: i.naturalWidth, h: i.naturalHeight}); }; i.onerror = () => rej('load failed'); i.src = url; });
  // draw the frame-sized region at (sx, sy) of an image 1:1 into the overlay; magenta marks pixels outside the image
  window.__show = (key, sx, sy) => { const i = window.__imgs[key]; const g = c.getContext('2d'); g.imageSmoothingEnabled = false; g.fillStyle = '#f0f'; g.fillRect(0, 0, c.width, c.height); const w = Math.min(c.width, i.naturalWidth - sx), h = Math.min(c.height, i.naturalHeight - sy); g.drawImage(i, sx, sy, w, h, 0, 0, w, h); c.style.display = 'block'; return {w, h}; };
  // draw the whole image scaled to W2 x H2 (keep it inside the frame) for a cheap preview
  window.__fit = (key, W2, H2) => { const i = window.__imgs[key]; const g = c.getContext('2d'); g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high'; g.fillStyle = '#f0f'; g.fillRect(0, 0, c.width, c.height); g.drawImage(i, 0, 0, W2, H2); c.style.display = 'block'; return {W2, H2}; };
  window.__hide = () => { c.style.display = 'none'; };
  // ChatGPT keeps a hidden Stop button after a reply, so only a visible one means busy
  window.__isBusy = () => [...document.querySelectorAll('button[aria-label*="Stop"], [data-testid="stop-button"]')].some(b => b.offsetParent !== null);
  window.__wait = async (maxS) => { for (let k = 0; k < maxS; k++) { if (!window.__isBusy()) break; await sleep(1000); } return window.__isBusy(); };
  // type a one-paragraph prompt into the visible composer and press its Send button
  window.__typeAndSend = async (text) => {
    window.__hide();
    const ed = [...document.querySelectorAll('[contenteditable=true]')].find(e => e.offsetParent !== null);
    if (!ed) return 'no composer';
    ed.focus();
    document.execCommand('insertText', false, text);
    await sleep(800);
    const btn = [...document.querySelectorAll('button')].find(b => (b.getAttribute('aria-label') === 'Send' || b.getAttribute('data-testid') === 'send-button') && b.offsetParent !== null);
    if (!btn) return 'no send button; composer text: ' + ed.innerText.slice(0, 80);
    window.__oldGen = [...document.querySelectorAll('img')].filter(x => /Generated image/.test(x.alt || '')).map(x => x.src);
    btn.click();
    await sleep(2500);
    return 'sent, busy=' + window.__isBusy();
  };
  // keep the newest generated image (one not on the page when the prompt was sent) as a blob under a key
  window.__grab = async (key, fitW, fitH) => {
    const ims = [...document.querySelectorAll('img')].filter(i => /Generated image/.test(i.alt || '') && !window.__oldGen.includes(i.src));
    const im = ims[ims.length - 1];
    if (!im) return null;
    const cv = document.createElement('canvas'); cv.width = im.naturalWidth; cv.height = im.naturalHeight;
    cv.getContext('2d').drawImage(im, 0, 0);
    window.__blobs[key] = await new Promise(res => cv.toBlob(res, 'image/png'));
    const r = await window.__load(key, URL.createObjectURL(window.__blobs[key]));
    if (fitW) window.__fit(key, fitW, fitH);
    return r;
  };
  return 'helpers ready, overlay ' + c.width + 'x' + c.height;
})()
