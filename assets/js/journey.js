/*
 * journey.js - the journey through the questions (index.html; also the earlier version,
 * index-a.html).
 *
 * - Fades each step in as it arrives (adds .in) and out as it leaves.
 * - Marks the current dot on the left; on the landing (#human) the dots open out into
 *   the list of questions.
 * - Remembers that this browser has reached the landing; later visits open straight on it
 *   (unless the address asks for a step, e.g. #to-be-lost, or ends in ?again).
 * - index-a.html only: clicking a work opens it full screen (a painting shows its title;
 *   nothing links away); the arrows step through that step's works. On index.html the
 *   works aren't clickable, so this part is skipped.
 */
{
  const KEY = 'journey-seen';
  const steps = [...document.querySelectorAll('.step')];
  const dots = [...document.querySelectorAll('.dots a')];

  // Returning visitors land on the landing. (Storage can be unavailable; then everyone starts
  // at the top.)
  let seen = false;
  try {
    seen = localStorage.getItem(KEY) === '1';
  } catch {}
  if (seen && !location.hash && !location.search.includes('again')) {
    // Jump straight there (not the smooth scroll), and again once the page has loaded.
    const jump = () => scrollTo({ top: document.getElementById('human').offsetTop, behavior: 'instant' });
    jump();
    addEventListener('load', jump, { once: true });
  }

  // The ↓ arrows and the dots glide to their step (the address keeps the step's name).
  document.addEventListener('click', (e) => {
    const a = e.target.closest('.next, .dots a');
    if (!a) return;
    e.preventDefault();
    const to = document.querySelector(a.getAttribute('href'));
    const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
    to.scrollIntoView({ behavior: still ? 'instant' : 'smooth' });
    history.replaceState(null, '', a.getAttribute('href'));
  });

  // Which step is on screen: fade it in, mark its dot, note the landing.
  const io = new IntersectionObserver(
    (entries) => {
      for (const en of entries) {
        en.target.classList.toggle('in', en.isIntersecting);
        if (!en.isIntersecting) continue;
        const id = en.target.id;
        dots.forEach((d) => d.toggleAttribute('aria-current', d.dataset.step === id));
        document.body.classList.toggle('at-human', id === 'human');
        if (id === 'human')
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
      String(t ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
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
