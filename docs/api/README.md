# ATR Quant ML — Research API

**BUILD 015 | API v1 | Package 0.1.0**

Read-only REST integration for archived quantitative
research results.

## Overview

The ATR Quant ML Research API provides structured access
to historical scientific results without recalculating
experiments or retraining models.

| Resource | Inventory |
|---|---:|
| Research experiments | 5 |
| REST paths | 11 |
| CSV datasets | 33 |
| Dataset rows | 14,475 |
| PNG charts | 67 |
| Registered JSON metadata resources | 12 |
| Archive manifest entries | 156 |

## Architecture

```mermaid
flowchart TD
    A[Research Client] --> B[FastAPI / Uvicorn]
    B --> C[HTTP Security and Validation]
    C --> D[Research Registry]
    D --> E[Archive Repository]
    E --> F[SHA-256 Integrity Service]
    F --> G[Frozen Research Archives]
```

The API requires no database and does not provide
live trading, order execution, market data downloading,
model retraining or investment recommendations.

## Installation

Python 3.12 or later is required by the project.

From the repository root:

```bash
python -m venv .venv
```

Activate the environment on Windows Git Bash:

```bash
source .venv/Scripts/activate
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install the project and API dependencies:

```bash
python -m pip install -e .
python -m pip install -r requirements-api.txt
python -m pip check
```

The API requirements file records tested dependency
versions. It is not a complete transitive dependency lock.

Research archives must be available locally.

Run the service from the repository root unless
an alternative archive root is explicitly configured.

The installed Python package alone does not guarantee
that the research archives are available.

## Start the API

```bash
python -m uvicorn atr_quant_ml.api.app:create_app \
    --factory \
    --host 127.0.0.1 \
    --port 8000
```

Default service address:

http://127.0.0.1:8000

Stop the interactive server with Ctrl+C.

## Interactive documentation

| Interface | URL |
|---|---|
| Swagger UI | http://127.0.0.1:8000/docs |
| ReDoc | http://127.0.0.1:8000/redoc |
| OpenAPI JSON | http://127.0.0.1:8000/openapi.json |
| Health | http://127.0.0.1:8000/health |

Swagger UI and ReDoc may require internet access
to load external browser assets.

The exported machine-readable contract is available
in [openapi.json](openapi.json).

## Research registry

| Experiment | Build | Research scope |
|---|---|---|
| EXP003-ROBUSTNESS | 010 | Statistical robustness |
| EXP004 | 011 | Signal optimization |
| EXP005 | 012 | Market regime analysis |
| EXP006 | 013 | Portfolio allocation |
| EXP007 | 014 | Reserved historical holdout |

## REST endpoints

All documented research and system endpoints use GET.

| Endpoint | Description |
|---|---|
| `/health` | Service liveness |
| `/api/v1/version` | API and package identification |
| `/api/v1/experiments` | Experiment catalog |
| `/api/v1/experiments/{id}` | Scientific metadata and limitations |
| `/api/v1/experiments/{id}/datasets` | Dataset catalog |
| `/api/v1/experiments/{id}/datasets/{name}` | Paginated dataset |
| `/api/v1/experiments/{id}/metrics` | Archived economic metrics |
| `/api/v1/experiments/{id}/statistics` | Archived statistical inference |
| `/api/v1/experiments/{id}/charts` | Chart catalog |
| `/api/v1/experiments/{id}/charts/{name}` | Original PNG image |
| `/api/v1/experiments/{id}/integrity` | Archive integrity report |

Health reports application liveness, not archive readiness.

## Quick start

```bash
curl http://127.0.0.1:8000/health

curl http://127.0.0.1:8000/api/v1/version

curl http://127.0.0.1:8000/api/v1/experiments

curl http://127.0.0.1:8000/api/v1/experiments/EXP007/metrics
```

## Pagination

Dataset, metrics and statistics endpoints support:

| Parameter | Default | Constraint |
|---|---:|---|
| offset | 0 | Non-negative integer |
| limit | 100 | Integer from 1 to 1000 |

Example:

```bash
curl "http://127.0.0.1:8000/api/v1/experiments/EXP007/datasets/portfolio_metrics?offset=2&limit=1"
```

Dataset responses include:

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

Source row ordering and native column names are preserved.
Numeric and boolean values are represented using JSON types.
Missing values are represented as JSON null.

Numeric conversion uses Python integer and floating-point
representations. CSV scalar types are inferred per cell.

An offset beyond the final row returns an empty page.

## Economic metrics

Dedicated archived economic metrics are available for
EXP004, EXP006 and EXP007.

EXP003-ROBUSTNESS and EXP005 return an explicit
available=false response with an explanatory reason.

No missing metrics are reconstructed or fabricated.

## Statistical results

The statistics endpoint returns registered historical
hypothesis-testing tables.

Native statistical schemas, testing families, adjusted
p-values, confidence intervals, missing values and
non-testable outcomes are preserved.

## Research charts

Retrieve the chart catalog:

```bash
curl http://127.0.0.1:8000/api/v1/experiments/EXP007/charts
```

Download an original chart:

```bash
curl --fail \
    http://127.0.0.1:8000/api/v1/experiments/EXP007/charts/EXP007_01_executive_summary \
    -o EXP007_01_executive_summary.png
```

Charts are returned as original verified PNG bytes.
The API does not regenerate, resize or recompress them.

The ETag contains the quoted SHA-256 digest.
Chart responses use Cache-Control: no-cache.
Conditional requests currently return the verified
content rather than a 304 response.

## Archive integrity

```bash
curl http://127.0.0.1:8000/api/v1/experiments/EXP007/integrity
```

The integrity endpoint reports missing, mismatched and
uncovered files separately.

HTTP 200 indicates that an integrity report was generated.
Clients must inspect checksums_valid and coverage_complete.

The legacy statistical robustness archive contains one
uncovered .gitattributes file. This exception is preserved.

SHA-256 verifies consistency against the local manifest,
not publisher authenticity.

Only explicitly registered, manifest-covered resources
may be served.

## HTTP errors

| Status | Meaning |
|---|---|
| 404 | Unknown route, experiment or resource |
| 405 | Unsupported HTTP method |
| 422 | Invalid request parameters |
| 500 | Unexpected internal error |
| 503 | Unavailable or invalid archive resource |

Controlled research errors and unexpected internal
errors use code and message fields.

Framework-generated routing and validation errors
may use FastAPI's standard detail field.

Example internal error:

```json
{
  "code": "internal_error",
  "message": "An internal server error occurred."
}
```

## Python integration

With the server running, a minimal HTTPX client can
retrieve the research catalog:

```python
import httpx

with httpx.Client(
    base_url="http://127.0.0.1:8000",
    timeout=30,
    trust_env=False,
) as client:
    response = client.get("/api/v1/experiments")
    response.raise_for_status()
    print(response.json())
```


### Complete integration example

With the local API server running:

```bash
python docs/api/examples.py
```

The [example client](examples.py) demonstrates experiment
discovery, dataset pagination, statistical results,
archive integrity reporting and PNG checksum verification.

The client does not modify research archives.

## Security model

- Localhost deployment by default.
- Read-only research endpoints.
- Explicit resource allowlists.
- Path traversal and symbolic link protection.
- Resource verification before delivery.
- No unrestricted CORS configuration.
- Sanitized internal error responses.
- HTTP security headers.
- No-store caching policy for ordinary responses.

Application settings fix the API version,
research-only flags and pagination limits.

Uvicorn binding is controlled separately by its
command-line arguments.

The service does not provide remote authentication,
TLS termination or rate limiting. Public deployment
requires a separate security review.

Local archives and server logs must be protected
by appropriate operating-system permissions.

## Scientific limitations

All results are historical.

EXP007 is a reserved historical holdout evaluation,
not prospective validation.

Original data provenance was not independently verified.

Its primary scientific objective was not achieved.
Incremental LSTM predictive value was not established.
Historical performance does not establish future profitability.

The API preserves archived results and their limitations.
It does not constitute a trading recommendation engine.

## Validation

BUILD 015 F.2 final quality gate:

| Quality indicator | Result |
|---|---:|
| Historical regression tests passed | 1,173 |
| API tests passed | 838 |
| Global tests passed | 2,011 |
| HTTP integration tests passed | 44 |
| Security tests passed | 48 |
| Documentation tests passed | 46 |
| API statement coverage | 609/609 (100%) |
| API branch coverage | 136/136 (100%) |
| SHA-256 entries verified | 238 |
| Failed tests | 0 |

One symbolic link test was skipped on the Windows
validation environment.

One Starlette/HTTPX deprecation warning remains.
The tested dependencies are preserved.

Coverage is not a security certification.

Run the regression suite:

```bash
python -m pytest -q
```

## Specification

See the frozen
[BUILD 015 API specification](../protocols/BUILD015_api_specification.md).

---

*A research project by [Algotradingresearch.com](https://algotradingresearch.com)*
