"""Headless browser QA. Does not publish or use native Computer Use."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

from playwright.sync_api import sync_playwright


def run(base_url, executable=None, output=Path("/tmp/treasury-lab-browser")):
    output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, executable_path=executable)
        context = browser.new_context(viewport={"width": 1440, "height": 1100}, reduced_motion="reduce")
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        response = page.goto(f"{base_url}/treasury-lab/", wait_until="networkidle")
        assert response.status == 200
        page.wait_for_selector('#treasury-lab[data-ready="true"]')
        assert page.locator('#curve-chart svg').count() == 1
        assert 'Observed' not in page.locator('#curve-chart svg').text_content()
        assert 'Fitted' not in page.locator('#curve-chart svg').text_content()
        assert 'Random Walk forecast' in page.locator('#curve-chart svg').text_content()
        assert 'Both curves are forecasts' in page.locator('#curve-explanation').inner_text()
        assert page.locator('#lag-field').is_hidden()
        assert page.locator('.lab-intro').inner_text() == 'Eight maturities. Three factors. A transparent view of what might come next.'
        assert not any(dash in page.title() for dash in ('—', '–'))
        assert page.locator('#data-status .lab-date-grid > div').count() == 3
        assert not page.locator('#ranking-details').evaluate('(element) => element.open')
        assert not page.locator('#factor-details').evaluate('(element) => element.open')
        assert not page.locator('#behind-forecast').evaluate('(element) => element.open')
        assert 'more accurate' in page.locator('#historical-winner').inner_text()
        assert not page.locator('#performance-details').evaluate('(element) => element.open')
        assert 'completed forecasts' in page.locator('#test-period').inner_text()
        assert page.locator('#performance-title').inner_text() == 'Which approach predicted yields better?'
        assert 'same date' in page.locator('#curve-explanation').inner_text()
        assert 'only the 10-year treasury' in page.locator('#history-explanation').inner_text()
        assert 'calendar dates' in page.locator('#history-explanation').inner_text()
        assert 'previous six years of completed forecasts' in page.locator('#benchmark-message').inner_text()
        assert 'six-year validation error' in page.locator('#selection-verdict').inner_text()
        assert page.locator('#model option').all_text_contents() == ['Historically Best Model', 'AR', 'VAR', 'Random Walk']
        assert 'Forecasting Lab' in page.locator('h1').inner_text()
        page.screenshot(path=str(output / 'desktop.png'), full_page=True)
        page.locator('#how-button').click()
        assert page.locator('#how-panel').is_visible()
        assert page.locator('#education-chart svg').count() == 1
        assert page.locator('.lab-process > li').count() == 3
        assert page.locator('.lab-process').evaluate('(element) => element.innerText.split(/\s+/).length') < 100
        before = page.locator('#education-chart').inner_html()
        page.locator('#level-slider').fill('7')
        page.locator('#level-slider').dispatch_event('input')
        assert page.locator('#education-chart').inner_html() != before
        page.screenshot(path=str(output / 'education.png'), full_page=True)
        page.locator('#close-how').click()

        # Exercise every meaningful model selection through the actual UI.
        data_url = page.locator('#treasury-lab').get_attribute('data-manifest')
        manifest = context.request.get(f'{base_url}{data_url}').json()
        directory = data_url.rsplit('/', 1)[0]
        snapshot = context.request.get(f"{base_url}{directory}/{manifest['snapshot']}").json()
        checks = 0
        for maturity in snapshot['config']['maturities']:
            for horizon in snapshot['config']['horizons']:
                for family in ('BEST', 'AR', 'VAR', 'RW'):
                    for lag in (['BEST', '1', '2', '3', '4', '5'] if family in ('AR', 'VAR') else ['BEST']):
                        result = page.evaluate('''([maturity, horizon, family, lag]) => {
                          for (const [id, value] of [['maturity', maturity], ['horizon', horizon], ['model', family], ['lag', lag]]) {
                            const control = document.getElementById(id); control.value = value;
                            control.dispatchEvent(new Event('change', {bubbles: true}));
                          }
                          document.getElementById('forecast-form').requestSubmit();
                          return {model: document.getElementById('treasury-lab').dataset.selectedModel,
                            yield: document.getElementById('forecast-yield').textContent,
                            lagVisible: !document.getElementById('lag-field').hidden,
                            modelError: document.getElementById('model-rmse').textContent,
                            benchmarkError: document.getElementById('rw-rmse').textContent,
                            errorGap: document.getElementById('error-gap').textContent,
                            comparisonBars: window.echarts.getInstanceByDom(document.getElementById('performance-chart')).getOption().series[0].data.length,
                            curves: window.echarts.getInstanceByDom(document.getElementById('curve-chart')).getOption().series.map(series => series.data)};
                        }''', [maturity, str(horizon), family, lag])
                        selected = snapshot['evaluation'][str(horizon)]['selected'][maturity]
                        expected_model = ('RW' if family == 'RW' else selected['all'] if family == 'BEST'
                                          else selected[family] if lag == 'BEST' else f'{family}{lag}')
                        m = snapshot['config']['maturities'].index(maturity)
                        expected_yield = snapshot['models'][expected_model]['yield_path'][horizon - 1][m]
                        test_values = snapshot['evaluation'][str(horizon)]['test']
                        scope = 'all' if family == 'BEST' else family if family in ('AR', 'VAR') and lag == 'BEST' else None
                        predicted = (test_values['strategies'][scope]['predictions'] if scope
                                     else test_values['forecasts'][expected_model])
                        rmse = lambda values: 100 * math.sqrt(sum((a[m] - f[m]) ** 2 for a, f in zip(test_values['actual'], values)) / test_values['n'])
                        expected_error = rmse(predicted)
                        benchmark_error = rmse(test_values['forecasts']['RW'])
                        as_number = lambda value: float(value.replace('bp', '').replace(',', '').replace('−', '-').strip())
                        assert abs(as_number(result['modelError']) - expected_error) <= .00501
                        assert abs(as_number(result['benchmarkError']) - benchmark_error) <= .00501
                        assert abs(as_number(result['errorGap']) - (expected_error - benchmark_error)) <= .00501
                        assert result['comparisonBars'] == (1 if family == 'RW' else 2)
                        assert result['model'] == expected_model
                        assert abs(float(result['yield'].replace(',', '')) - expected_yield) <= .000501
                        assert result['lagVisible'] == (family in ('AR', 'VAR'))
                        assert result['curves'][0] == snapshot['models'][expected_model]['yield_path'][horizon - 1]
                        assert len(result['curves']) == (1 if family == 'RW' else 2)
                        if family != 'RW':
                            assert result['curves'][1] == snapshot['models']['RW']['yield_path'][horizon - 1]
                        checks += 1
        print(f'Browser: {checks} real control combinations match exported forecasts.', flush=True)

        page.select_option('#model', 'VAR')
        page.select_option('#lag', '5')
        page.locator('#generate-button').click()
        page.locator('#behind-forecast > summary').click()
        page.locator('#fit-details > summary').click()
        page.wait_for_selector('#fit-chart svg')
        assert 'Observed' in page.locator('#fit-chart svg').text_content()
        assert 'Fitted Diebold' in page.locator('#fit-chart svg').text_content()
        assert 'not a future prediction' in page.locator('#fit-details').inner_text()
        assert page.locator('#math-content #model-coefficients').is_visible()
        assert not page.locator('#model-coefficients').evaluate('(element) => element.open')
        page.locator('#model-coefficients > summary').click()
        assert page.locator('#math-content .lab-matrix').count() == 5
        assert page.locator('#math-content .lab-matrix').first.is_visible()
        assert page.locator('#math-content .lab-math-key').count() >= 2
        for horizon in (1, 3, 6, 12):
            page.select_option('#horizon', str(horizon))
            page.locator('#generate-button').click()
            rows = page.locator('.lab-iteration-table tbody tr')
            assert rows.count() == 1 + len(set([1] + ([2] if horizon > 1 else []) + [horizon]))
            last_values = rows.last.locator('td').all_text_contents()[-3:]
            expected_factors = snapshot['models']['VAR5']['factor_path'][horizon - 1]
            for actual_value, expected_value in zip(last_values, expected_factors):
                assert abs(float(actual_value.replace(',', '')) - expected_value) <= .000051
        page.select_option('#model', 'AR')
        page.select_option('#lag', '2')
        page.locator('#generate-button').click()
        assert page.locator('#math-content .lab-matrix').count() == 0
        assert page.locator('.lab-driver-meaning').count() == 3
        assert page.locator('.lab-first-step').count() == 3
        page.locator('#performance-details > summary').click()
        assert page.locator('#score-context-body tr').count() == 3
        assert f"Why {snapshot['evaluation']['12']['test']['n']} forecasts?" in page.locator('#test-count-note').inner_text()
        assert 'fixed AR(2)' in page.locator('#test-choice-note').inner_text()
        page.locator('#alternative-details > summary').click()
        page.wait_for_selector('#alternative-performance-chart svg')
        assert 'AR-only search' in page.locator('#alternative-performance-chart svg').text_content()
        page.locator('#sequential-details > summary').click()
        test = snapshot['evaluation']['12']['test']
        sequential = test['strategies']['AR']
        m = snapshot['config']['maturities'].index('10Y')
        assert 'The future yield is still unknown' in page.locator('#decision-intro').inner_text()
        assert page.locator('#decision-previous').is_disabled()
        assert page.locator('#decision-number').inner_text() == f"Forecast 1 of {test['n']}"
        first_id = sequential['selected_models'][0][m]
        assert f'{first_id[:-1]}({first_id[-1]})' in page.locator('#decision-example').inner_text()
        assert '31 Dec 2021' in page.locator('#decision-example').inner_text()
        assert abs(float(page.locator('#decision-predicted').inner_text().rstrip('%')) - sequential['predictions'][0][m]) < .00051
        assert abs(float(page.locator('#decision-actual').inner_text().rstrip('%')) - test['actual'][0][m]) < .00051
        first_error = sequential['errors_pp'][0][m]
        assert f"too {'low' if first_error > 0 else 'high'}" in page.locator('#decision-error').inner_text()
        assert f"{abs(first_error * 100):.1f} bp" in page.locator('#decision-error').inner_text()
        page.locator('#decision-next').click()
        assert page.locator('#decision-slider').input_value() == '1'
        page.locator('#decision-previous').click()
        assert page.locator('#decision-slider').input_value() == '0'
        assert page.locator('#decision-previous').is_disabled()

        page.locator('#decision-slider').fill(str(test['n'] - 1))
        page.locator('#decision-slider').dispatch_event('input')
        last_id = sequential['selected_models'][-1][m]
        assert f'{last_id[:-1]}({last_id[-1]})' in page.locator('#decision-example').inner_text()
        assert page.locator('#decision-number').inner_text() == f"Forecast {test['n']} of {test['n']}"
        assert page.locator('#decision-next').is_disabled()
        assert abs(float(page.locator('#decision-predicted').inner_text().rstrip('%')) - sequential['predictions'][-1][m]) < .00051
        assert 'overall error score above combines' in page.locator('#decision-context').inner_text()
        page.locator('#sequential-details > details > summary').click()
        assert page.locator('#test-decisions-body tr').count() == 12
        assert 'Selection-rule RMSE' in page.locator('#test-statistics').inner_text()
        page.select_option('#model', 'VAR')
        page.select_option('#lag', '5')
        page.locator('#generate-button').click()
        page.locator('#precision-toggle').click()
        assert page.locator('#precision-toggle').get_attribute('aria-pressed') == 'true'
        assert page.locator('#model-coefficients').evaluate('(element) => element.open')
        first_coefficient = page.locator('.lab-matrix td').first.inner_text()
        assert len(first_coefficient.split('.')[-1]) == 6
        page.locator('#precision-toggle').click()
        assert len(page.locator('.lab-matrix td').first.inner_text().split('.')[-1]) == 4
        page.locator('#factor-details > summary').click()
        page.wait_for_selector('#factor-0 svg')
        assert 'solid lines' in page.locator('#factor-dynamics-intro').inner_text()
        page.locator('#contribution-details > summary').click()
        page.wait_for_selector('#contribution-chart svg')
        assert 'Bars above zero add' in page.locator('#contribution-chart-intro').inner_text()
        page.locator('#selection-method > summary').click()
        page.locator('#ranking-details > summary').click()
        page.wait_for_selector('#all-performance-chart svg')
        assert page.locator('#ranking-body tr').count() == 11
        page.locator('#recent-details > summary').click()
        assert page.locator('#recent-ranking-body tr').count() == 11
        assert 'not forecasts of the next 12 months' in page.locator('#recent-details').inner_text()
        page.select_option('#model', 'RW')
        page.locator('#generate-button').click()
        assert page.locator('#rw-factor-note').is_visible()
        assert page.locator('#fit-details').is_hidden()
        assert 'Every point is a Random Walk forecast' in page.locator('#curve-explanation').inner_text()
        assert page.locator('#math-content .lab-matrix').count() == 0
        assert '0.0 bp' in page.locator('#forecast-change').inner_text()
        assert 'no yield change' in page.locator('#contribution-title').inner_text()
        assert 'does not predict or combine' in page.locator('#calculation-steps').inner_text()
        with page.expect_download() as download:
            page.locator('#download-result').click()
        assert download.value.suggested_filename.endswith('RW.json')
        page.locator('button[data-range="all"]').click()
        assert page.locator('button[data-range="all"]').get_attribute('aria-pressed') == 'true'
        page.select_option('#model', 'BEST')
        page.locator('#generate-button').click()
        assert page.locator('.lab-calculation > li').count() == 3
        improvement = 100 * (1 - test['strategies']['all']['rmse_pp'][m] / test['rw_rmse_pp'][m])
        assert f'{abs(improvement):.2f}%' in page.locator('#relative-rmse').inner_text()
        assert 'latest choice' in page.locator('#test-choice-note').inner_text()
        # Resizing or changing the theme must not silently apply pending selections.
        applied_model = page.locator('#treasury-lab').get_attribute('data-selected-model')
        page.select_option('#model', 'RW')
        page.set_viewport_size({'width': 375, 'height': 1000})
        page.wait_for_timeout(250)
        assert page.locator('#treasury-lab').get_attribute('data-selected-model') == applied_model
        assert 'Ready to update' in page.locator('#selection-state').inner_text()
        page.select_option('#model', 'BEST')
        page.locator('#generate-button').click()

        for width in (375, 768, 1440):
            page.set_viewport_size({"width": width, "height": 1000})
            page.wait_for_timeout(200)
            if not page.evaluate('document.documentElement.scrollWidth <= window.innerWidth + 1'):
                page.screenshot(path=str(output / f'overflow-{width}.png'), full_page=True)
                print(page.evaluate('''() => ({width:innerWidth,scroll:document.documentElement.scrollWidth,
                  elements:[...document.querySelectorAll('#treasury-lab *')].map(el=>({id:el.id,tag:el.tagName,
                  width:el.getBoundingClientRect().width,right:el.getBoundingClientRect().right,
                  cls:typeof el.className==='string'?el.className:''})).filter(el=>el.right>innerWidth+1).slice(0,12)})'''), flush=True)
                raise AssertionError(f'Horizontal overflow at {width}')
            assert page.locator('#forecast-yield').is_visible()
            page.screenshot(path=str(output / f'responsive-{width}.png'), full_page=True)
        page.evaluate("document.documentElement.setAttribute('data-theme', 'dark')")
        page.wait_for_timeout(200)
        page.screenshot(path=str(output / 'dark.png'), full_page=True)

        # Corrupted bundle: explicit error and disabled controls, with no fake forecast.
        bad = context.new_page()
        bad.route('**/snapshot-*.json', lambda route: route.fulfill(status=200, content_type='application/json', body='{}'))
        bad.goto(f'{base_url}/treasury-lab/', wait_until='networkidle')
        bad.wait_for_selector('#lab-error:not([hidden])')
        assert bad.locator('#generate-button').is_disabled()
        assert bad.locator('#results').is_hidden()
        bad.close()

        # An old valid snapshot must warn while keeping the last valid results visible.
        stale = context.new_page()
        stale_snapshot = json.loads(json.dumps(snapshot))
        stale_snapshot['meta']['retrieved_at'] = '2020-01-01T00:00:00Z'
        payload = json.dumps(stale_snapshot, separators=(',', ':')).encode()
        stale_manifest = dict(manifest)
        stale_manifest['retrieved_at'] = stale_snapshot['meta']['retrieved_at']
        stale_manifest['sha256'] = hashlib.sha256(payload).hexdigest()
        stale.route('**/manifest.json', lambda route: route.fulfill(status=200, content_type='application/json', body=json.dumps(stale_manifest)))
        stale.route('**/snapshot-*.json', lambda route: route.fulfill(status=200, content_type='application/json', body=payload))
        stale.goto(f'{base_url}/treasury-lab/', wait_until='networkidle')
        stale.wait_for_selector('#treasury-lab[data-ready="true"]')
        assert stale.locator('#data-status').get_attribute('class').endswith('is-stale')
        assert stale.locator('#results').is_visible()
        stale.close()
        assert not errors, errors
        print('Browser: charts, equations, education sliders, responsive layouts, theme, export, corrupt-data rejection and stale warnings passed.', flush=True)
        browser.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8765')
    parser.add_argument('--executable', default=os.environ.get('CHROME_EXECUTABLE'))
    parser.add_argument('--output', type=Path, default=Path('/tmp/treasury-lab-browser'))
    args = parser.parse_args()
    run(args.url.rstrip('/'), args.executable, args.output)
