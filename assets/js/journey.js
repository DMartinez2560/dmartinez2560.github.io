/*
 * journey.js - the journey through the questions (index.html; also the earlier version,
 * index-a.html).
 *
 * - index.html opens on the landing (#human). It holds there until the visitor chooses
 *   "Begin exploring" or the way out (scrolling just nudges the way in), so that the
 *   first move is a click and the music can start. A visitor who has reached the last
 *   question before gets the returning landing (<html class="returning">): the way out
 *   first, and "walk through again".
 * - One question per scroll on computers, however fast the wheel; also with the keys.
 * - Fades each step in as it arrives (adds .in) and out as it leaves, and marks the
 *   current dot on the left.
 * - index-a.html (the earlier version, which ends on the landing): returning visitors
 *   jump straight to the landing.
 * - index-a.html only: clicking a work opens it full screen (a painting shows its title;
 *   nothing links away); the arrows step through that step's works. On index.html the
 *   works aren't clickable, so this part is skipped.
 */
{
  const KEY = 'journey-seen';
  const html = document.documentElement;
  const steps = [...document.querySelectorAll('.step')];
  const dots = [...document.querySelectorAll('.dots a')];
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  // index.html opens on the landing; index-a.html (the earlier version) ends on it.
  const opensOnLanding = steps[0].id === 'human';

  // Has this browser been through the questions before? (Storage can be unavailable; then
  // everyone is a first-time visitor.) ?again in the address shows the first visit anyway.
  let seen = false;
  try {
    seen = localStorage.getItem(KEY) === '1' && !location.search.includes('again');
  } catch {}

  // Glide (or jump, for people who prefer less motion) to a step, and keep its name in
  // the address.
  const go = (step) => {
    if (!step) return;
    step.scrollIntoView({ behavior: still ? 'instant' : 'smooth' });
    history.replaceState(null, '', '#' + step.id);
  };

  if (opensOnLanding) {
    // A returning visitor sees the way out first (see the landing in index.html).
    html.classList.toggle('returning', seen);

    // The page stays on the landing until the visitor chooses: "Begin exploring" (which,
    // being a click, also lets the music start) or the way out. Scrolling meanwhile gives
    // the way in a gentle pulse. Arriving with an address for a later step skips this.
    const startHere = !location.hash || location.hash === '#human';
    if (startHere) {
      html.classList.add('held');
      scrollTo({ top: 0, behavior: 'instant' });
      const way = document.querySelector(seen ? '.alt.again' : '.out.begin');
      const nudge = () => {
        if (!html.classList.contains('held')) return;
        way.classList.remove('nudge');
        void way.offsetWidth; // restart the animation
        way.classList.add('nudge');
      };
      addEventListener('wheel', nudge, { passive: true });
      addEventListener('touchmove', nudge, { passive: true });
      addEventListener('keydown', (e) => {
        if (['ArrowDown', 'PageDown', ' ', 'End'].includes(e.key)) nudge();
      });
    }
  } else if (seen && !location.hash) {
    // index-a.html: returning visitors jump straight to the landing at the end.
    const jump = () =>
      scrollTo({ top: document.getElementById('human').offsetTop, behavior: 'instant' });
    jump();
    addEventListener('load', jump, { once: true });
  }

  // The ↓ arrows, the dots, "Begin exploring" and "walk through again" glide to their step.
  document.addEventListener('click', (e) => {
    const a = e.target.closest('.next, .dots a, a.begin, a.again');
    if (!a) return;
    e.preventDefault();
    html.classList.remove('held');
    go(document.querySelector(a.getAttribute('href')));
  });

  // One question per scroll on computers, however fast or sensitive the wheel or trackpad:
  // a flick moves one step, and the rest of that flick (a trackpad's glide, a free-spinning
  // wheel) is ignored until the wheel has been still for a moment and the step has arrived.
  // The arrow keys, Page Up/Down and Space do the same. Phones scroll as usual.
  const desk = matchMedia('(min-width: 761px)');
  const here = () => {
    const mid = innerHeight / 2;
    return steps.findIndex((s) => {
      const r = s.getBoundingClientRect();
      return r.top <= mid && r.bottom > mid;
    });
  };
  const move = (dir) => go(steps[Math.max(0, Math.min(steps.length - 1, here() + dir))]);
  let lastWheel = 0;
  let busyUntil = 0;
  let movedThisFlick = false;
  addEventListener(
    'wheel',
    (e) => {
      if (!desk.matches || e.ctrlKey) return; // ctrl+wheel is zoom
      e.preventDefault();
      if (html.classList.contains('held')) return;
      const now = performance.now();
      if (now - lastWheel > 220) movedThisFlick = false; // a new flick
      lastWheel = now;
      if (movedThisFlick || now < busyUntil || Math.abs(e.deltaY) < 4) return;
      movedThisFlick = true;
      busyUntil = now + 800;
      move(e.deltaY > 0 ? 1 : -1);
    },
    { passive: false },
  );
  addEventListener('keydown', (e) => {
    if (!desk.matches || html.classList.contains('held') || e.metaKey || e.ctrlKey || e.altKey)
      return;
    if (e.target.closest('input, textarea, select, button, a')) {
      if (e.key === ' ') return; // Space presses a focused button or link
    }
    const dir = { ArrowDown: 1, PageDown: 1, ' ': 1, ArrowUp: -1, PageUp: -1 }[e.key];
    if (!dir) return;
    e.preventDefault();
    const now = performance.now();
    if (now < busyUntil) return;
    busyUntil = now + 600;
    move(e.shiftKey && e.key === ' ' ? -1 : dir);
  });

  // Which step is on screen: fade it in, mark its dot, note the landing and the end.
  // Reaching the last question counts as having been through (index-a.html: the landing).
  const last = opensOnLanding ? steps[steps.length - 1].id : 'human';
  const io = new IntersectionObserver(
    (entries) => {
      for (const en of entries) {
        en.target.classList.toggle('in', en.isIntersecting);
        if (!en.isIntersecting) continue;
        const id = en.target.id;
        dots.forEach((d) => d.toggleAttribute('aria-current', d.dataset.step === id));
        document.body.classList.toggle('at-human', id === 'human');
        document.body.classList.toggle('at-end', id === last);
        if (id === last)
          try {
            localStorage.setItem(KEY, '1');
          } catch {}
      }
    },
    { threshold: 0.5 },
  );
  steps.forEach((s) => io.observe(s));

  // Full-screen view of a work, stepping through the works of the same step (only where
  // the works are buttons, i.e. index-a.html).
  if (document.querySelector('button.work')) {
    let list = [];
    const esc = (t) =>
      String(t ?? '').replace(
        /[&<>"]/g,
        (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c],
      );
    const lb = Lightbox({
      label: 'Full-screen view',
      className: 'lb-wall',
      count: () => list.length,
      // Just the work, and a painting's title; no links out, so nobody wanders off mid-way.
      render: (i) => {
        const w = list[i].dataset;
        const cap = w.painting ? `<figcaption>${esc(w.title)}</figcaption>` : '';
        return `<figure class="wfull"><img src="${esc(w.src)}" alt="${esc(w.title)}">${cap}</figure>`;
      },
    });
    document.addEventListener('click', (e) => {
      const b = e.target.closest('button.work');
      if (!b) return;
      list = [...b.closest('.step').querySelectorAll('.work')];
      lb.open(list.indexOf(b));
    });
  }
}
