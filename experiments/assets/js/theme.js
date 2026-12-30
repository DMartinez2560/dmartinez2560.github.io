/*
 * theme.js - EXPERIMENT: previews a guide's style over the normal site.
 * Add ?theme=skater (or painter, atelier, engineer) to any page that loads this script; the
 * choice is remembered in this browser until ?theme=default. With no theme chosen it does
 * nothing. The styles are in experiments/assets/css/themes/<name>.css, loaded after the
 * page's own CSS.
 */
(() => {
  const THEMES = ['skater', 'painter', 'atelier', 'engineer'];
  let theme = new URLSearchParams(location.search).get('theme');
  try {
    if (theme === 'default') localStorage.removeItem('theme');
    else if (THEMES.includes(theme)) localStorage.setItem('theme', theme);
    theme = localStorage.getItem('theme');
  } catch {}
  if (!THEMES.includes(theme)) return;
  document.documentElement.dataset.theme = theme;
  const link = document.createElement('link');
  link.rel = 'stylesheet';
  link.href = `experiments/assets/css/themes/${theme}.css`;
  document.head.append(link);
})();
