# See the precedent behind every endpoint

A vision deck for the endpoint precedent knowledge network, in the same style as the CRA deck in `cashew-nut/E298`.

- `index.html` is the deck. Open it in a browser. Arrow keys move between slides and step through the chat walkthrough on slide 4, N shows speaker notes, T starts the timer.
- Slide 4 is a mock-up of the experience: a ClinDev endpoint designer asks for precedent for IGA 0/1 at week 16 in atopic dermatitis and gets similar trials, results, the FDA label passage and the EMA assessors' comments, then compares their own design and drafts an endpoint rationale.
- Slide 5 is an interactive network of the five medicines, their FDA labels and EPARs, ten phase 3 trials and three endpoints.

The interface is a mock-up, and study ADX-301 is fictional. Trial figures come from public sources, as of 16 December 2026: the DUPIXENT, ADBRY, RINVOQ, CIBINQO and EBGLYSS labels via openFDA, the Dupixent EPAR (EMA/512262/2017), ClinicalTrials.gov records for the ten trials, and DeVito et al., Lancet 2020;395:361-9.

## Publishing

`.github/workflows/pages.yml` publishes this folder to GitHub Pages on every push to `main` that changes `deck/`, and can be run by hand from the Actions tab. Pages has to be switched on once: Settings > Pages > Source: GitHub Actions. The site is then at https://cashew-nut.github.io/endpoint-designer/ and, as the repository is public, anyone with the link can open it.
