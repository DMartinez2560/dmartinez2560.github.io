/*
 * fade.js - the slow fades between the dark rooms and the light site.
 * Loaded in the <head> of every page, so that a page arriving mid-fade starts covered
 * (no flash) and then fades in. The styles are at the end of main.css.
 *
 * - Out of the questions into the light (any link to Home there: "Out of the darkness and
 *   into the light", "or go straight to the site", the red skip ↓, the name on the
 *   landing): the plum fades to light, then Home fades in.
 * - Back to the questions (the plum ↑ by the name, the footer question): the page fades
 *   to plum, then the landing fades in.
 * - Into the Wander page (any link to wander.html): the page fades to the Wander room's
 *   dark, then the wall fades in.
 * - With sound on, sound.js plays a transition sound over each of these and asks for a
 *   longer fade (Fade.slow) so the sound can ring out.
 * - People who prefer less motion get plain links, with no fade.
 */
(() => {
  const html = document.documentElement;
  const SLOW = 900; // ms; the usual length (the 0.9s in main.css)
  const COLOURS = { light: '#edf2f6', dark: '#1e0218', wander: '#120c14' };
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

  // Which links fade, and into which colour: returns { link, url, to } or null.
  // (sound.js uses this too, to know when to play the transition sound.)
  const target = (e) => {
    if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return null;
    const page = document.body.dataset.page;
    let link;
    if (page === 'journey' && (link = e.target.closest('a[href="home.html"]')))
      return { link, url: link.href, to: 'light' };
    if (page !== 'journey' && (link = e.target.closest('a.to-q, a.footq')))
      return { link, url: 'index.html#human', to: 'dark' };
    if (page !== 'wander' && (link = e.target.closest('a[href="wander.html"]')))
      return { link, url: link.href, to: 'wander' };
    return null;
  };
  window.Fade = { target, slow: 0 };

  const leave = ({ url, to }) => {
    if (still) return (location.href = url);
    const ms = window.Fade.slow || SLOW;
    store('fade', to);
    html.style.setProperty('--fade', COLOURS[to]);
    html.style.setProperty('--fade-ms', ms + 'ms');
    html.classList.add('fade-leave');
    setTimeout(() => (location.href = url), ms);
  };

  document.addEventListener('click', (e) => {
    if (e.defaultPrevented) return;
    const t = target(e);
    if (t) {
      e.preventDefault();
      leave(t);
    }
  });
})();
