# University dropout: a static model comparison

The bilingual Astro demo compares two saved academic models for two fictional notebook profiles. The browser displays prerendered comparisons and never calls a prediction endpoint. These estimates are not advice about real students.

## Netlify build settings

| Setting | Value |
| --- | --- |
| Base directory | `local-demo` |
| Build command | `npm run build` |
| Publish directory | `dist` (relative to the base directory) |
| Node.js | 22 |

Import the repository into Netlify and select `main` as the production branch. The root [`netlify.toml`](../netlify.toml) sets the base directory, build command, and publish directory. The demo's [`.nvmrc`](.nvmrc) selects Node.js 22. Netlify publishes only the static site, not the study notebook. No adapter, functions, or Python process is needed.

## Run locally

From `local-demo`, run `npm ci` and `npm run dev`, then open [http://127.0.0.1:4324](http://127.0.0.1:4324). For a production check, run `npm run build` and serve only `dist/` with a static file server. Check both `/` (Spanish) and `/en/` (English).

## Regenerate and verify the profile data

From `local-demo`, with Python 3.10 or later:

```sh
python3 export_profiles.py
python3 -m unittest discover -s tests -v
```

Commit the regenerated `src/data/profile-estimates.json` with any changes to the model artifact or profile inputs. The exporter calls the existing Python inference function with the saved models in `models.json` and the fictional profiles in `examples.json`. The parity test checks all four profile/model pairs and both ordered feature lists. The legacy loopback Python service remains available for regression tests; Astro does not use it.

The interface shows whether the study's 0.5 cutoff was reached and whether the estimate went up or down between models. It keeps evaluation on the held-out test set separate from the fictional comparisons.

### Optional: replay the notebook

Download and extract `data.csv` from the [UCI dataset](https://doi.org/10.24432/C5MC89). With Python 3.12:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-train.txt
python train.py /path/to/data.csv
python export_profiles.py
DROPOUT_CSV=/path/to/data.csv python -m unittest discover -s tests -v
```

The independent replay evaluates the fictional rows with the notebook’s eight- and ten-feature models. Its original hypothetical-profile cell prints estimates for a different five-feature model. The replay also checks the saved held-out metrics.

Dataset: Realinho, Vieira Martins, Machado, and Baptista, UCI Machine Learning Repository (2021), CC BY 4.0. Typography: Newsreader, [SIL Open Font License](public/fonts/OFL-Newsreader.txt).

## Inicio rápido en español

En `local-demo`, ejecuta `npm ci` y `npm run dev`. Abre [http://127.0.0.1:4324](http://127.0.0.1:4324) para revisar los datos de los dos perfiles ficticios y comparar las estimaciones. La compilación estática (`npm run build`) genera `dist/`; no necesita un servidor de Python.
