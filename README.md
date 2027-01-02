# GlobalMart Electronics Data Platform on Azure

6DATA006W Big Data Analytics, Coursework 2

| Item | Value |
| --- | --- |
| Student | Imansa Mahathanthila |
| Student ID | 2083147 (w2083147), IIT ID 20230291 |
| Terminal digit (D0) | 7 |
| Track | ODD: Consumer Electronics Sales and Purchase Intention |
| Demonstration video (submission, 2 min 58 s) | https://youtu.be/N1hUjwaO1JQ  |
| Extended walkthrough (optional extra, 21 min 25 s, not part of the submission) | https://youtu.be/IkZVUI5l3m4 |
| Azure | Azure for Students, Korea Central, resource group `rga-bda-w2083147` |

The project takes one Kaggle file through four phases: a Delta lakehouse, a streaming pipeline with alerts, a serving layer with a dashboard, and machine learning with an LLM summary. The Silver table from Phase 1 feeds every later phase.

## 1. Dataset

| Item | Value |
| --- | --- |
| URL | https://www.kaggle.com/datasets/rabieelkharoua/consumer-electronics-sales-dataset |
| Publisher | rabieelkharoua (Kaggle) |
| Date accessed | 27 December 2026 |
| File | `consumer_electronics_sales_data.csv` |
| Size | 9,000 rows, 9 columns |
| Columns | ProductID, ProductCategory, ProductBrand, ProductPrice, CustomerAge, CustomerGender, PurchaseFrequency, CustomerSatisfaction, PurchaseIntent |
| Label | PurchaseIntent: 5,098 rows are 1 (56.6%) and 3,902 rows are 0 |
| Licence | CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ |

Notes:

- Every ProductID appears once.
- The Kaggle page describes the data as synthetic.
- The unmodified original is kept in `data/raw/`. It is in the submission ZIP and is not pushed to GitHub.
- `data/silver_export.csv` and `data/adx_clean.csv` are derived from this dataset. They contain changed and added columns.

### Download the original file

Create a free Kaggle account and an API token first, then run:

```powershell
pip install kaggle
kaggle datasets download -d rabieelkharoua/consumer-electronics-sales-dataset --unzip -p data/raw
```

## 2. What is native, derived and generated

| Field | Rule | Origin |
| --- | --- | --- |
| `record_id` | Source file name + row number | derived |
| `product_id`, `category` | ProductID and ProductCategory, trimmed | native |
| `primary_metric`, `scd_value` | ProductPrice, in the published currency | native |
| `secondary_metric` | CustomerSatisfaction, 1 to 5 | native |
| `target_label` | PurchaseIntent, 0 or 1 | native |
| `event_timestamp` (Silver) | 2025-01-01 00:00 UTC + row number × 5 minutes | generated |
| `summary_context` | Sentence from brand, category, price and satisfaction | generated |
| SCD price changes | First 500 products by ID, price + 5%, dated 2025-06-01 | generated, fixed rule |
| Streaming `event_type`, `latency_ms`, event time | Simulated with seed 42 from a recorded start time | simulated |
| Streaming `metric_value` | (CustomerSatisfaction − 3) ÷ 2 | derived |

- The raw-to-Silver mapping is in `phase1_lakehouse/phase1_bronze_silver_gold.py`.
- Every streaming event carries `origin: "simulated"`, the seed and the replay start time. `event_id` is the key for removing duplicates.
- The alert rule (`AvgMetricValue < 0`) and the Content Safety rule (severity 2 or higher) are coursework thresholds, not real business policies.

## 3. Folders

| Folder | Contents |
| --- | --- |
| `phase1_lakehouse/` | Bronze, Silver and Gold; SCD Type 2; RDD and DataFrame comparison; first look at the data |
| `phase2_streaming/` | Event producer, Stream Analytics query and the Azure Function (`function_app/`) |
| `phase3_serving/` | Cosmos DB load and RU benchmark, KQL queries (`adx/`) and the Streamlit app |
| `phase4_mlops/` | AutoML data preparation, LLM script, Content Safety check and `tests/` |
| `.github/workflows/evaluate.yml` | Runs `ruff` and the tests on every push |
| `data/` | Silver exports used by the later phases; `data/raw/` holds the original file |
| `outputs/` | Saved logs and results |
| `evidence/` | Original screenshots. Some show earlier folder names, such as `ml` and `serving` |

## 4. Deployed Microsoft Foundry model

| Item | Value |
| --- | --- |
| Model | gpt-4.1-mini |
| Version | 2025-04-14 |
| Deployment type | Global Standard |
| Region | Korea Central |
| Resource | aif-bda-w2083147 |

## 5. Setup

Python 3.12 on Windows PowerShell, from the project folder:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-ci.txt
```

No key is stored in this repository. Scripts that call Azure read these environment variables:

| Script | Variables |
| --- | --- |
| `phase2_streaming/producer.py` | `EH_CONN_STR` |
| `phase3_serving/cosmos_upsert.py`, `cosmos_ru_benchmark.py`, `app.py` (live mode) | `COSMOS_ENDPOINT`, `COSMOS_KEY` |
| `phase4_mlops/llm_inference.py` | `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT` |
| `phase4_mlops/content_safety_check.py` | `CONTENT_SAFETY_ENDPOINT`, `CONTENT_SAFETY_KEY` |

## 6. Verification commands

These run on a laptop and need no Azure account:

| Command | Expected result |
| --- | --- |
| `python phase1_lakehouse/look_at_data.py` | 9,000 rows, 9 columns, label share 0.566 (needs the file in `data/raw/`) |
| `python phase3_serving/export_gold_parquet.py` | `Silver rows: 9000 -> Gold products: 9000` |
| `streamlit run phase3_serving/app.py` | The dashboard opens in offline mode |
| `python phase4_mlops/prepare_automl_data.py` | 7,200 training rows and 1,800 test rows |
| `python phase4_mlops/llm_inference.py --offline` | `"passed": true` |
| `ruff check .` | `All checks passed!` |
| `python -m pytest phase4_mlops/tests -q` | `43 passed` |

## 7. Run the cloud phases

| Phase | Steps |
| --- | --- |
| 1 | Create an ADLS Gen2 account with the containers bronze, silver, gold and streaming. Upload the CSV to `bronze/raw/`. Import the three `phase1_*.py` files into a Databricks cluster in Dedicated mode, then run them in this order: Bronze, Silver and Gold; SCD Type 2; RDD and DataFrame |
| 2 | Create an Event Hubs namespace (1 throughput unit, 2 partitions), a Stream Analytics job (1 streaming unit) with `asa_query.sql`, and a Linux Function App with an Event Grid trigger on `streaming/asa/`. Then run `python phase2_streaming/producer.py --rate 10 --seconds 300` |
| 3 | Create a Cosmos DB Serverless container with the partition key `/product_id`, then run the upsert and benchmark scripts. Load `data/adx_clean.csv` into a free Azure Data Explorer cluster and run the files in `phase3_serving/adx/` |
| 4 | Run `prepare_automl_data.py` and start an AutoML classification job with a 15-minute limit. Deploy the model in section 4, then run `llm_inference.py` and `content_safety_check.py` |

Databricks, Event Hubs, Stream Analytics and Azure Machine Learning were deleted after each recording to control cost.

## 8. Use of AI tools

The use of generative AI in this coursework is declared on page 2 of the technical report.
