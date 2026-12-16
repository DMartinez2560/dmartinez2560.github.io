# danielenriquemartinez.com

Personal website of Daniel Enrique Martinez: paintings, photography, a journal,
a library, and engineering work. It is a plain static site (HTML, CSS and
JavaScript, no build step), hosted free on GitHub Pages.

## Folder structure

```
index.html            Home
paintings.html        All paintings, with filters
painting.html         One painting (template: painting.html#<painting-id>)
painting-series.html  One series of paintings (template: painting-series.html#<series-id>)
photography.html      Photographs and sets
journal.html          Journal feed and entries (journal.html#<entry-id>)
library.html          Bookshelf
about.html            About
engineering.html      Engineering overview
projects.html         All engineering projects
project-pages/        One page per engineering project (project-*.html)
publications.html     Papers and patent

assets/
  css/main.css        Styles shared by every page (colours are set at the top)
  css/<page>.css      Styles for one page (e.g. journal.css)
  css/utilities.css   Small helper classes (spacing, alignment)
  js/data.js          Paintings, painting series and books
  js/photos-data.js   Photographs
  js/journal-data.js  Journal entries
  js/app.js           Draws the painting pages, home page and library from data.js
  js/photos.js        Draws the Photography page
  js/journal.js       Draws the Journal page and journal posts on painting pages
  img/                Images (paintings p-*, books b-*, about a-*,
                      photo/ for photographs, ig/ for journal photos)
  fonts/              Fonts used by the site
  papers/             PDFs of papers, the patent and the CV

CNAME                 Connects the site to danielenriquemartinez.com (do not delete)
.nojekyll             Tells GitHub Pages to serve the files as they are (do not delete)
```

Pages that show lists of things (paintings, photos, journal, books) read their
content from the data files in `assets/js/`, so adding an item usually means
editing one data file and adding one image. Everything else (About,
Engineering, project pages, intro text) is written directly in the `.html` file.

## Common edits

**Change text on a page.** Open the page's `.html` file, find the text, edit it.

**Add a painting.**
1. Save the image in `assets/img/` as a `.jpg`, about 1400 px on the long side
   (under about 500 KB). Name it like `p-my-painting.jpg`.
2. In `assets/js/data.js`, copy one line of `PAINTINGS`, paste it, and change
   the values. The fields are explained at the top of that list. The `id`
   must be unique; it becomes the address `painting.html#my-painting`.
3. To put it in a series, add the series id to its `series` list, e.g.
   `series: ['moments-worth-the-distance'],`.

**Add a photograph.**
1. Save the image in `assets/img/photo/`, about 1000 px on the long side.
2. In `assets/js/photos-data.js`, copy one entry `{ ... },` and change it.
   Leave `title` empty (`''`) for an untitled photo. Give photos the same
   `set` to group them.

**Add a journal entry.**
1. Save the images in `assets/img/ig/`, named `<id>-1.jpg`, `<id>-2.jpg` ...
2. In `assets/js/journal-data.js`, copy one entry and change it. To link it to
   a painting, put the painting's `id` in `painting`.

**Add a book.** Save a photo of the cover as `assets/img/b-<name>.jpg` and add
an entry to `BOOKS` in `assets/js/data.js`.

**Start a new series of paintings.** Add an entry to `SERIES` in
`assets/js/data.js` with a new `id`, then add that id to the `series` list of
each painting in it. The series gets its own page at `painting-series.html#<id>`.

**Change a colour everywhere.** Edit the value in `:root` at the top of
`assets/css/main.css` (for example `--red`).

## Editing the data files

Each entry is one `{ ... },` block with one field per line, e.g.
`title: 'Ammoudi Bay',`. Text goes in quotes; lists go in `[ ]`; every line
ends with a comma. Optional fields can simply be left out. If a page comes up
empty after an edit, a comma or quote is usually missing: press F12 in the
browser, open Console, and it shows the file and line.

Image names are case-sensitive on the live site: `p-Leuven.jpg` and
`p-leuven.jpg` are different files.

## Preview and publish

- **Preview:** open `index.html` in a browser. Everything works offline.
- **Publish:** commit the changes and push to `main` (in GitHub Desktop:
  write a summary, "Commit to main", then "Push origin"). The live site
  updates within a minute or two.
