# BUILD 015 - Research API and Integration

## 1. Project

- Project: ATR Quant ML
- Organization: AlgoTradingResearch
- Build: 015
- API version: v1
- Package version: 0.1.0
- Research baseline: 3648e4419d1b62244eff9cc3a2d7562541231967
- Baseline regression tests: 1173

## 2. Objective

Provide a read-only REST API for archived quantitative
research results without recalculating experiments.

The API is a research integration service, not a live
trading system or investment recommendation engine.

## 3. Technology

- Python 3.12 or later
- FastAPI
- Pydantic V2
- Uvicorn
- HTTPX for integration testing
- Pytest
- OpenAPI and Swagger UI
- JSON and PNG responses

No additional database is required.

## 4. Research registry

| API ID | Build | Archive |
|---|---|---|
| EXP003-ROBUSTNESS | 010 | statistical_robustness |
| EXP004 | 011 | signal_optimization |
| EXP005 | 012 | market_regimes |
| EXP006 | 013 | portfolio_allocation |
| EXP007 | 014 | final_holdout |

Expected inventory:

- 5 research archives
- 162 archived files
- 156 manifest entries
- 33 CSV datasets
- 67 PNG charts

The registry uses explicit identifiers and approved
relative resource paths.

## 5. Application architecture

- app.py: application factory
- settings.py: validated application settings
- schemas.py: Pydantic response contracts
- registry.py: experiment and resource registry
- repository.py: read-only archive access
- integrity.py: manifest verification
- errors.py: controlled error handling
- routers/: HTTP routing layer

Application creation must not start a network server.

## 6. REST endpoints

All research endpoints use HTTP GET.

- /health
- /api/v1/version
- /api/v1/experiments
- /api/v1/experiments/{id}
- /api/v1/experiments/{id}/datasets
- /api/v1/experiments/{id}/datasets/{name}
- /api/v1/experiments/{id}/metrics
- /api/v1/experiments/{id}/statistics
- /api/v1/experiments/{id}/charts
- /api/v1/experiments/{id}/charts/{name}
- /api/v1/experiments/{id}/integrity
- /docs
- /openapi.json

## 7. Data contracts

Dataset responses contain:

- experiment_id
- dataset
- source
- sha256
- columns
- total
- offset
- limit
- count
- rows

Default limit: 100.
Maximum limit: 1000.
Default offset: 0.
Negative offsets and invalid limits are rejected.

Preserve source row ordering and native column names.
Preserve numeric and boolean types.
Missing values are represented as JSON null.
Non-finite numbers must not appear in JSON responses.
Do not replace undefined statistics with zero.
Do not silently round archived numeric results.

Dataset names are registered identifiers, not paths.

## 8. Economic metrics

Approved economic metric sources:

- EXP004: performance_summary.csv
- EXP006: economics/portfolio_metrics.csv
- EXP007: evaluation/portfolio_metrics.csv

Other experiments have no dedicated archived economic
metrics table and return an explicit unavailable response.

No economic metrics are reconstructed from charts.

## 9. Statistical results

Approved default statistical sources:

- EXP003-ROBUSTNESS: hypothesis_tests.csv
- EXP004: hypothesis_tests.csv
- EXP005: statistics/primary_hypothesis_tests.csv
- EXP006: statistics/primary_hypothesis_tests.csv
- EXP007: evaluation/primary_hypothesis_tests.csv

Preserve native statistical schemas and testing families.
Do not reinterpret historical p-values or conclusions.

Additional statistical tables remain accessible through
the registered dataset endpoints.

## 10. Scientific metadata

Expose research scope, provenance and limitations.

Preserve exploratory and conditional inference labels.
Preserve unavailable and non-testable results.
Preserve historical selection bias limitations.

EXP007 is a reserved historical holdout evaluation.
It is not prospective validation.
Its primary scientific objective was not achieved.
Incremental LSTM predictive value was not established.

## 11. Archive integrity

Verify SHA-256 against each root archive manifest.

Report:

- expected_files
- verified_files
- missing_files
- mismatched_files
- uncovered_files
- checksums_valid
- coverage_complete

The root manifest is excluded from coverage calculations.

The legacy statistical_robustness archive contains
13 manifest entries and one uncovered .gitattributes.

This exception is reported and preserved.
It must not be silently repaired.

Only registered, manifest-covered resources may be served.

Source manifests referring to unpublished artifacts are
not treated as standalone published archive manifests.

Checksums verify consistency, not publisher authenticity.

## 12. Security

- Read-only research resources
- Explicit resource allowlists
- Reject path traversal and absolute resource paths
- Reject paths escaping the configured archive root
- Reject symbolic links in served resource paths
- Verify resource integrity before serving content
- No arbitrary file access
- No order execution
- No model retraining
- No market data downloads
- No credentials in API responses
- No absolute local paths in public errors
- No unrestricted CORS configuration

Default server binding: 127.0.0.1:8000.

Remote deployment requires a separate security review,
authentication, TLS and operational controls.

## 13. Error handling

- 404: unknown experiment or resource
- 405: unsupported HTTP method
- 422: invalid request parameters
- 500: controlled internal error
- 503: unavailable or invalid archive resource

Unavailable economic metrics are represented explicitly
with available=false and an explanatory reason.

Never fabricate missing scientific results.

## 14. Dependency management

Preserve the BUILD 014 frozen pyproject.toml.

Use a separate API requirements file for BUILD 015.
Record the tested API dependency versions.

Installation must not require changing historical
research configurations or implementation manifests.

## 15. Validation

- All 1173 baseline tests remain successful
- New API unit tests
- HTTP integration tests
- Pagination and schema validation
- JSON null and boolean preservation
- Archive checksum verification
- Unknown resource handling
- Path traversal rejection
- Corrupted archive rejection
- OpenAPI generation
- Dependency integrity
- No historical archive modifications
- No experiment recalculation

## 16. Publication

Publish API source, tests, requirements, integration guide
and updated project documentation.

Do not publish local credentials, raw market data,
private model binaries or temporary test artifacts.

---

*A research project by [Algotradingresearch.com](https://algotradingresearch.com)*
