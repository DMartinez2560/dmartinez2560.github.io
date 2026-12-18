/*
 * fade.js - the slow fade between the dark journey and the light site, both ways.
 * Loaded in the <head> of every page, so that a page arriving mid-fade starts covered
 * (no flash) and then fades in. The styles are at the end of main.css.
 *
 * - Leaving the journey for the light (the "Out of the darkness and into the light" button,
 *   the red skip ↓, the name on the landing): the plum fades to light, then Home fades in.
 * - Back to the questions (the plum ↑ by the name, the footer question): the page fades
 *   to plum, then the landing fades in.
 * - People who prefer less motion get plain links, with no fade.
 */
(() => {
  const html = document.documentElement;
  const SLOW = 900; // ms; keep in step with the 0.9s in main.css
  const COLOURS = { light: '#edf2f6', dark: '#1e0218' };
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const store = (k, v) => {
    try {
      return v === undefined ? sessionStorage.getItem(k) : sessionStorage.setItem(k, v);
    } catch {}
  };
  const clear = () => html.classList.remove('fade-leave', 'fade-cover', 'fade-lift');

  // Arriving mid-fade: start covered, then lift the cover.
  const arriving = store('fade');
  store('fade', '');
  if (arriving && COLOURS[arriving] && !still) {
    html.style.setProperty('--fade', COLOURS[arriving]);
    html.classList.add('fade-cover');
    addEventListener('DOMContentLoaded', () =>
      requestAnimationFrame(() => requestAnimationFrame(() => html.classList.add('fade-lift'))),
    );
    setTimeout(clear, SLOW + 1500);
  }
  // Coming back with the browser's Back button: no leftover cover.
  addEventListener('pageshow', (e) => e.persisted && clear());

  const leave = (url, to) => {
    if (still) return (location.href = url);
    store('fade', to);
    html.style.setProperty('--fade', COLOURS[to]);
    html.classList.add('fade-leave');
    setTimeout(() => (location.href = url), SLOW);
  };

  document.addEventListener('click', (e) => {
    if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    const onJourney = document.body.dataset.page === 'journey';
    const out = onJourney && e.target.closest('a.out, a.skip, a.logo.sig');
    const back = !onJourney && e.target.closest('a.to-q, a.footq');
    if (out) {
      e.preventDefault();
      leave(out.href, 'light');
    } else if (back) {
      e.preventDefault();
      leave('index.html#human', 'dark');
    }
  });
})();
