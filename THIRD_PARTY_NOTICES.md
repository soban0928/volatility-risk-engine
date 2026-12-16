# Third-party notices

The dashboard serves the following third-party assets from the package itself (`src/volengine/api/static/app/`), so it works without internet access. Each asset's full licence text is shipped next to it.

| Asset | Version | Licence | Source | Shipped files | Integrity of the npm tarball |
|---|---|---|---|---|---|
| Apache ECharts | 6.1.0 | Apache License 2.0 | npm `echarts` | `vendor/echarts-6.1.0/echarts.min.js`, `LICENSE`, `NOTICE` | `sha512-q0yaFPggC9FUdsWH4blavRWFmxdrIodbkoKNAjJudAI6CA9gNPxHtV2RcZNEepZVlk4yvBYkOkbk6HIVpIyHZA==` |
| Inter (variable, Latin subset) | 5.3.2 (Fontsource packaging of Inter) | SIL Open Font License 1.1 | npm `@fontsource-variable/inter` | `fonts/inter-5.3.2/inter-latin-wght-normal.woff2`, `OFL.txt` | `sha512-uCZvVMkXSHx/ZIfx4ahVFFH1iyI+Lm2utPI5X12NXXfoAjWBm50tC6N9clm5vBrAl0Fm0sa5Vrnr1qYGcEs67A==` |
| IBM Plex Mono (400 and 500, Latin subset) | 5.3.2 (Fontsource packaging of IBM Plex Mono) | SIL Open Font License 1.1 | npm `@fontsource/ibm-plex-mono` | `fonts/ibm-plex-mono-5.3.2/ibm-plex-mono-latin-{400,500}-normal.woff2`, `OFL.txt` | `sha512-FTiS2Eikv25AeMo5qslJhEAV4VWzREQE37VzgXCd3ekccNCGaegEhJdj+rPTvAIxNbshImF1GzOcLFQR9d6T/w==` |

## Required notices

**Apache ECharts**

```
Apache ECharts
Copyright 2017-2026 The Apache Software Foundation

This product includes software developed at
The Apache Software Foundation (https://www.apache.org/).
```

ECharts' `LICENSE` file also lists the licences of the components it bundles. It is shipped unmodified.

**Inter.** Copyright 2016 The Inter Project Authors (https://github.com/rsms/inter). The font is licensed under the SIL Open Font License, Version 1.1.

**IBM Plex Mono.** Copyright 2017 IBM Corp. The font is licensed under the SIL Open Font License, Version 1.1.

Under the OFL, the fonts may be bundled with software. They are not sold on their own, and their reserved font names are not used for modified versions. The fonts are shipped unmodified.

## Development-only tools

These tools are not shipped in the package and are not served to users.

| Tool | Version | Licence | Use |
|---|---|---|---|
| Playwright for Python | pinned in `uv.lock` | Apache License 2.0 | Browser tests (`tests/browser/`), run against a locally installed Chrome |

## Market data

None of these licences, and no software licence chosen for this project, grants any right to third-party market data. Market data comes from Yahoo Finance (via `yfinance`), Cboe and FRED under their own terms, which restrict redistribution; none is distributed with this project (README, section 18). The synthetic demonstration (`volengine demo`) uses no market data.
