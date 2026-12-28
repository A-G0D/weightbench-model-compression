"""End-to-end Chromium check using Python Playwright and a system browser."""
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

server = subprocess.Popen(['node', 'server.mjs'], env={**os.environ, 'PORT': '0'},
                          stdout=subprocess.PIPE, text=True)
try:
    url = server.stdout.readline().strip()
    assert url.startswith('http://127.0.0.1:')
    with TemporaryDirectory() as directory, sync_playwright() as play:
        dest = Path(directory)
        browser = play.chromium.launch(executable_path=os.getenv('CHROMIUM') or shutil.which('chromium'))
        page = browser.new_page(viewport={'width': 1320, 'height': 960})
        errors = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.on('request', lambda r: errors.append(r.url) if not r.url.startswith(url+'/') else None)
        page.set_default_timeout(15000)
        page.goto(url)
        page.wait_for_selector('#results:visible')
        assert '71,880' in page.inner_text('#parity')
        assert '95.88%' in page.inner_text('tr.dense')
        assert 'New errors (10)' in page.inner_text('#filter')
        assert '564' in page.inner_text('#cases')
        page.click('#next')
        assert '2 of 10' in page.inner_text('#cases')
        page.click('#prev')
        page.select_option('#filter', 'fixed')
        assert '1 of 8' in page.inner_text('#cases')
        with page.expect_download() as model:
            page.click('#download')
        model.value.save_as(dest/'int4.wbt')
        with page.expect_download() as report:
            page.click('#export')
        report.value.save_as(dest/'report.json')
        subprocess.run(['node','src/cli.mjs','--replay',str(dest/'report.json'),
                        '--out',str(dest/'replayed')], check=True)
        assert (dest/'int4.wbt').read_bytes() == (dest/'replayed/int4.wbt').read_bytes()
        assert (dest/'int4.wbt').stat().st_size == 2248
        page.click('tr.int8 button')
        page.select_option('#filter', 'changed')
        assert 'No matching' in page.inner_text('#cases')
        page.click('#help')
        page.wait_for_selector('dialog[open]')
        page.keyboard.press('Escape')
        for width in (980, 768, 390, 320):
            page.set_viewport_size({'width': width, 'height': 880})
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
            assert page.evaluate('document.querySelector(".scroll").scrollWidth <= document.querySelector(".scroll").clientWidth')
        page.click('tr.sparse button')
        page.select_option('#split', 'validation')
        page.select_option('#rounds', '12')
        page.focus('#prune')
        page.keyboard.press('End')
        assert 'Settings changed' in page.inner_text('#status')
        page.click('#run')
        page.wait_for_selector('#results:visible')
        assert '25,560' in page.inner_text('#parity')
        assert '3,552 / 3,552' in page.inner_text('#inspect')
        page.reload()
        page.wait_for_selector('#results:visible')
        assert page.input_value('#split')=='validation'
        assert page.input_value('#prune')=='100'
        assert page.input_value('#rounds')=='12'
        assert not errors, errors
        browser.close()
        print('Browser PASS, export, CLI replay, filters, settings and responsive layout')
finally:
    server.terminate()
    server.wait()
