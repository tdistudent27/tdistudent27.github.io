# Tommaso de Martino — Personal Website

Source for [tdistudent27.github.io](https://tdistudent27.github.io), built with Jekyll and the al-folio theme. The site contains my profile, CV, research projects and interactive US Treasury Yield Curve Forecasting Lab.

## Content

- `_pages/`: About, Projects, CV and the 404 page.
- `_projects/`: personal project pages, including projects intentionally hidden with `published: false`.
- `assets/proj/`, `assets/pdf/` and `assets/html/HumanDev.html`: project figures, reports and CV.
- `assets/img/`: personal photographs and favicon.
- `assets/json/resume.json` and `_data/`: CV and social settings.
- `treasury-lab/` and `assets/treasury-lab/`: the interactive Forecasting Lab and its validated data snapshots.
- `_forecasting/`: Python generation, validation, tests and [lab documentation](_forecasting/README.md).
- `_layouts/`, `_includes/`, `_sass/`, `_plugins/`, `_scripts/` and the remaining asset libraries: site rendering, styling and functionality.

The original theme's demo posts, announcements, book review, sample publications and demo media have been removed. Project visibility remains controlled by each project's front matter; hidden personal work is retained in the source.

## Local preview

Install Ruby, Bundler, Node.js and ImageMagick, then run:

```sh
bundle install
RUBYOPT=-EUTF-8 bundle exec jekyll serve --host 127.0.0.1
```

Open `http://127.0.0.1:4000`. To build the production artifact without starting a server:

```sh
JEKYLL_ENV=production RUBYOPT=-EUTF-8 bundle exec jekyll build
```

An ordinary site build uses the saved Forecasting Lab snapshots and does not require the private research repository. Regenerating forecasts and running the Python checks require the pinned research checkout and dependencies described in the [lab documentation](_forecasting/README.md#local-generation-tests-and-preview).

## Publication and data updates

GitHub Pages uses **GitHub Actions** as its source. `.github/workflows/deploy.yml` builds and publishes normal pushes to `main`. `.github/workflows/treasury-refresh.yml` retrieves FRED data, runs the model checks, generates validated snapshots and publishes the site daily at 06:23 UTC.

The daily workflow requires these settings in the website repository:

- Actions repository variable `TREASURY_PRODUCTION_ENABLED`: `true`.
- Actions repository secret `TREASURY_RESEARCH_TOKEN`: a fine-grained token restricted to `tdistudent27/diebold_li_model` with **Contents: Read-only** permission. Renew it before expiration.

Failed refreshes preserve the last valid forecasts. The public website runs JavaScript against saved JSON data; it does not expose the private Python research checkout.

## Credits

The site's theme is based on [al-folio](https://github.com/alshedivat/al-folio). Its MIT license and attribution are preserved in [LICENSE](LICENSE). The Forecasting Lab includes the [Apache ECharts license](assets/treasury-lab/ECHARTS-LICENSE.txt).
