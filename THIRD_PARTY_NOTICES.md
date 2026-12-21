# Third-party notices

llm-relay is released under the MITNC-1.0 License (`LicenseRef-MITNC-1.0`; see `LICENSE`). The components
below were adapted from other open-source projects and are redistributed under
their original terms, reproduced here in full as those terms require.

## claude-code-cache-fix

- Upstream: https://github.com/cnighswonger/claude-code-cache-fix (v1.7.2)
- Used in: `src/llm_relay/proxy/cc_cache_fix.py` (request normalisation for
  stable prompt caching: tool ordering and `cache_control` TTL handling)
- License: MIT

```
MIT License

Copyright (c) 2026 Chris Nighswonger, Victor Sun (@VictorSun92), @jmarianski

If you contributed to this work and are not listed above, please open an issue
or pull request — we want to credit everyone properly.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Direct repository contributions under the prior MIT license

Prior to the license transition to MITNC-1.0 (`LicenseRef-MITNC-1.0`, commit
`fd90c46`), direct external contributions by Chris Nighswonger were submitted
under the MIT License then in effect for this repository. As of `HEAD`, lines
from 11 of those commits (`9761c91`, `8551643`, `d54085a`, `7a63afa`,
`cd5760d`, `0677c99`, `117b02f`, `3f2b685`, `41cb7d8`, `e5aa91a`, `7459c21`;
646 lines across 12 files) remain present in:

- `src/llm_relay/api/routes.py`
- `src/llm_relay/dashboard/static/app.js`
- `src/llm_relay/dashboard/static/index.html`
- `src/llm_relay/dashboard/static/style.css`
- `src/llm_relay/display/static/app.js`
- `src/llm_relay/display/static/index.html`
- `src/llm_relay/history/static/app.js`
- `src/llm_relay/history/static/index.html`
- `src/llm_relay/i18n.py`
- `src/llm_relay/orch/executor.py`
- `src/llm_relay/proxy/db.py`
- `tests/test_orch/test_executor.py`

Those external contributions remain licensed under the MIT License under which
they were contributed (and PyPI release `0.9.7` remains published under MIT).
Both MIT license notice editions that were in effect in `LICENSE` across that
contribution window are reproduced in full below.

### Edition 1 (effective from `9761c91`)

```
MIT License

Copyright (c) 2026 QuartzUnit

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Edition 2 (effective through `7459c21`)

```
MIT License

Copyright (c) 2026 hmj / QuartzUnit

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
