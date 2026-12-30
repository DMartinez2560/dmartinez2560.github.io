/*
 * sound.js - the site's music and sounds. Loaded in the <head> of every page (deferred).
 * The audio files are in assets/audio/.
 *
 * - Music (ambient.mp3) loops softly in the dark rooms: the questions (index.html,
 *   index-a.html), the Wander page, and the 3D studio and The Archivist in experiments/. It
 *   picks up where it left off from room to room.
 * - transition.mp3 plays over each slow fade (see fade.js): out of the questions into the
 *   light, back to the questions with the ↑, and into the Wander page. With sound on,
 *   those fades last a little longer (OUT_MS) so the sound can ring out.
 * - button.mp3 plays on every click on something clickable: links (the top bar, the
 *   tiles and rows on Home, paintings, photo sets, journal and Chronicles entries),
 *   buttons, filters and the pop-out arrows. A link to another page waits a moment
 *   (CLICK_MS) before leaving, so the click is heard. In the questions, it plays each
 *   time a new question comes on screen, whether by scrolling, the ↓ arrows or the dots.
 * - The round speaker button at the bottom right of every page turns all sound off and
 *   on; the choice is remembered in this browser. Sound is on unless turned off.
 * - Browsers only allow sound after a visitor's first click, tap or key press on a page,
 *   so the music starts then (scrolling alone doesn't count). Some browsers let it
 *   start straight away when arriving from another page of the site.
 */
(() => {
  const MUSIC = 0.55; // music volume (0 to 1)
  const FX = 0.6; // button and transition volume
  const OUT_MS = 1600; // the length of a fade with its transition sound
  const CLICK_MS = 160; // a link to another page waits this long, so its click is heard
  // Everything that can be clicked: links, buttons, photo prints, Wander pieces...
  // (links that fade get the transition sound instead)
  const CLICKABLE = 'a[href], button, summary, [role="button"]';

  const page = document.body.dataset.page;
  const musicHere =
    page === 'journey' || page === 'wander' || page === 'room' || page === 'archivist';

  const remember = (k, v) => {
    try {
      return v === undefined ? localStorage.getItem(k) : localStorage.setItem(k, v);
    } catch {}
  };
  let on = remember('sound') !== 'off'; // the visitor's choice
  const setSlow = () => window.Fade && (window.Fade.slow = on ? OUT_MS : 0);
  setSlow();

  const sound = (file) => {
    const a = new Audio('assets/audio/' + file);
    a.volume = FX;
    return a;
  };
  const button = sound('button.mp3');
  const transition = sound('transition.mp3');
  const play = (a) => {
    if (!on) return;
    a.currentTime = 0;
    a.play().catch(() => {});
  };

  // ---- Music (dark rooms only) -----------------------------------------------------
  const music = new Audio();
  let playing = false; // whether the music is actually playing
  let ramp;
  // Fade the music's volume to `to` over `ms` milliseconds.
  const fadeTo = (to, ms) => {
    cancelAnimationFrame(ramp);
    const from = music.volume;
    const t0 = performance.now();
    const step = (t) => {
      const k = Math.min(1, (t - t0) / ms);
      music.volume = Math.min(1, Math.max(0, from + (to - from) * k));
      if (k < 1) ramp = requestAnimationFrame(step);
      else if (to === 0 && !playing) music.pause();
    };
    ramp = requestAnimationFrame(step);
  };
  const start = () => {
    if (!musicHere || !on || playing) return;
    if (!music.src) {
      music.src = 'assets/audio/ambient.mp3'; // only downloaded once it starts
      music.loop = true;
      music.volume = 0;
      try {
        const at = +sessionStorage.getItem('music-at');
        if (at) music.currentTime = at;
      } catch {}
    }
    music
      .play()
      .then(() => {
        playing = true;
        fadeTo(MUSIC, 2000);
      })
      .catch(() => {}); // not allowed yet: waits for the first click, tap or key
  };
  const stop = () => {
    playing = false;
    fadeTo(0, 500);
  };
  if (musicHere) {
    start();
    for (const type of ['pointerdown', 'pointerup', 'click', 'keydown', 'touchend']) {
      document.addEventListener(type, start, { passive: true });
    }
    // Remember where the music was, for the next dark room.
    addEventListener('pagehide', () => {
      try {
        if (music.src) sessionStorage.setItem('music-at', music.currentTime);
      } catch {}
    });
  }

  // ---- The speaker button (bottom right, every page) -------------------------------
  const ICON_ON =
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 9h4l5-4v14l-5-4H4z"/><path d="M16 8.5a5 5 0 0 1 0 7M18.5 6a8.5 8.5 0 0 1 0 12" fill="none"/></svg>';
  const ICON_OFF =
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 9h4l5-4v14l-5-4H4z"/><path d="M16.5 9.5l5 5M21.5 9.5l-5 5" fill="none"/></svg>';
  const toggle = document.createElement('button');
  toggle.type = 'button';
  toggle.className = 'sound';
  toggle.setAttribute('aria-label', 'Sound');
  const draw = () => {
    toggle.setAttribute('aria-pressed', on);
    toggle.title = on ? 'Turn sound off' : 'Turn sound on';
    toggle.innerHTML = on ? ICON_ON : ICON_OFF;
  };
  draw();
  document.body.append(toggle);
  toggle.addEventListener('click', () => {
    on = !on;
    remember('sound', on ? 'on' : 'off');
    draw();
    setSlow();
    if (on) {
      play(button); // the sound coming back on is the confirmation
      start();
    } else stop();
  });

  // ---- Clicks: the transition over a fade, or the button sound ---------------------
  document.addEventListener('click', (e) => {
    const fade = window.Fade && window.Fade.target(e);
    if (fade) {
      play(transition);
      if (playing) fadeTo(0, OUT_MS); // the music fades with the page
      return;
    }
    if (e.target.closest('.sound')) return; // handled by the speaker button itself
    // In the questions, links to another question (the arrows, the dots, "Begin
    // exploring") get their sound when that question arrives (below), so it isn't heard
    // twice.
    if (page === 'journey' && e.target.closest('a[href^="#"]')) return;
    const el = e.target.closest(CLICKABLE);
    if (!el || !on) return;
    play(button);
    // A link that leaves this page (another page of the site, or another site in the same
    // tab): hold it a moment so the click is heard, then go. Links that stay on the page
    // (#...), open a new tab, or were already handled by the page (pop-outs) just click.
    if (
      el.tagName !== 'A' ||
      e.defaultPrevented ||
      el.target === '_blank' ||
      el.hasAttribute('download')
    )
      return;
    if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    const url = new URL(el.href, location.href);
    if (!/^(https?|file):$/.test(url.protocol)) return; // not mailto: and the like
    if (
      url.origin === location.origin &&
      url.pathname === location.pathname &&
      url.search === location.search
    )
      return;
    e.preventDefault();
    setTimeout(() => (location.href = url.href), CLICK_MS);
  });

  // ---- The questions: the button sound as each new question comes on screen --------
  // Not for the first one shown, nor in the first second (a returning visitor is taken
  // straight to the landing).
  if (page === 'journey') {
    let current = null;
    let ready = false;
    setTimeout(() => (ready = true), 1000);
    const watch = new IntersectionObserver(
      (entries) => {
        for (const e of entries) {
          if (!e.isIntersecting || e.target === current) continue;
          if (current && ready) play(button);
          current = e.target;
        }
      },
      { threshold: 0.5 },
    );
    document.querySelectorAll('.step').forEach((s) => watch.observe(s));
  }
})();
