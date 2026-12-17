/*
 * lightbox.js - the pop-out view shared by Photography, Paintings, Home, Journal, Chronicles,
 * Engineering and Wander.
 *
 * A page creates one with
 *   const lb = Lightbox({ label: 'Painting', count: () => list.length, render: (i) => '<html>' });
 * and calls lb.open(i) to show item i. The arrows step through the items, Esc or a
 * click outside closes it, and clicking a link inside closes it before following the link
 * (links that open in a new tab leave it open).
 * Optional: onOpen(i) and onClose() run when it opens/steps and closes; className adds a
 * class to the pop-out (e.g. 'lb-cards' for the card layout below).
 * Styles are in main.css under "Pop-out view".
 *
 * Paintings (app.js) show the painting as large as the screen allows, with a small card
 * beside it; its "Beyond the canvas" button swaps in one long card with the details,
 * journal posts and photos. Journal entries (journal.js) use one card: title and caption
 * on top, then all the photos in two columns (Lightbox.photos).
 */
window.Lightbox = (opts) => {
  const lb = document.createElement('div');
  lb.className = 'lb' + (opts.className ? ' ' + opts.className : '');
  lb.hidden = true;
  lb.setAttribute('role', 'dialog');
  lb.setAttribute('aria-modal', 'true');
  lb.setAttribute('aria-label', opts.label || 'Enlarged view');
  lb.innerHTML = `<div class="lctl">
    <button type="button" class="pv" aria-label="Previous">←</button>
    <button type="button" class="nx" aria-label="Next">→</button>
    <button type="button" class="x" aria-label="Close">✕</button>
  </div><div class="lbox"></div>`;
  document.body.append(lb);
  const box = lb.querySelector('.lbox');
  let cur = 0;

  const paint = () => {
    box.innerHTML = opts.render(cur);
    box.scrollTop = 0;
    const many = opts.count() > 1;
    lb.querySelector('.pv').hidden = !many;
    lb.querySelector('.nx').hidden = !many;
    if (opts.onOpen) opts.onOpen(cur);
  };
  const open = (i) => {
    cur = i;
    paint();
    lb.hidden = false;
    // Start at the top. (paint() also does this, but a hidden box keeps its old scroll
    // position, so it has to be reset again once the pop-out is showing.)
    box.scrollTop = 0;
    document.body.style.overflow = 'hidden';
    lb.querySelector('.x').focus();
  };
  const close = () => {
    if (lb.hidden) return;
    lb.hidden = true;
    document.body.style.overflow = '';
    if (opts.onClose) opts.onClose();
  };
  const step = (d) => {
    const n = opts.count();
    cur = (cur + d + n) % n;
    paint();
  };

  lb.querySelector('.x').onclick = close;
  lb.querySelector('.pv').onclick = () => step(-1);
  lb.querySelector('.nx').onclick = () => step(1);
  lb.addEventListener('click', (e) => {
    if (e.target === lb) close();
    else {
      const a = e.target.closest('.lbox a');
      if (a && a.target !== '_blank') close();
    }
  });
  addEventListener('keydown', (e) => {
    if (lb.hidden) return;
    if (e.key === 'Escape') close();
    if (e.key === 'ArrowRight' && opts.count() > 1) step(1);
    if (e.key === 'ArrowLeft' && opts.count() > 1) step(-1);
  });
  // redraw() shows the current item again (e.g. after switching what render() draws).
  return { open, close, step, redraw: paint, box, current: () => cur, isOpen: () => !lb.hidden };
};

// Photos in two columns, dealt left/right in order, so a long set stays easy to scroll
// through (used in painting and journal pop-outs). `srcs` are image addresses.
window.Lightbox.photos = (srcs, alt = '') =>
  `<div class="cimgs">${[0, 1]
    .map(
      (c) =>
        `<div>${srcs
          .filter((_, i) => i % 2 === c)
          .map((s) => `<img src="${s}" alt="${alt}" loading="lazy">`)
          .join('')}</div>`,
    )
    .join('')}</div>`;
