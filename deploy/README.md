# Deploying to Google Cloud (optional)

The project runs entirely on a laptop with no cloud account. This folder shows how the same code
would run as a scheduled, serverless job on Google Cloud. **These steps are a template. They are
not exercised in CI and need a GCP project with billing enabled** (new accounts get free credit;
a daily run costs well under $1/month).

```
Cloud Scheduler (weekdays 18:00 ET)
      └─> Cloud Run Job  riskpipe-daily   (container from deploy/Dockerfile)
              ├─ yfinance -> validate -> regimes -> VaR/ES -> backtest   (SQLite inside the job)
              ├─ mirror analytical tables -> BigQuery dataset  riskpipe
              └─ Gemini on Vertex AI -> guarded briefing -> Cloud Logging
                      (LLM calls + guardrail outcomes logged to llm_calls)
```

## One-time setup
```bash
PROJECT_ID=my-project; REGION=us-central1
gcloud config set project $PROJECT_ID
gcloud services enable run.googleapis.com artifactregistry.googleapis.com \
    cloudbuild.googleapis.com aiplatform.googleapis.com bigquery.googleapis.com cloudscheduler.googleapis.com

# Least-privilege service account for the job
gcloud iam service-accounts create riskpipe-runner
for role in roles/aiplatform.user roles/bigquery.dataEditor roles/bigquery.jobUser; do
  gcloud projects add-iam-policy-binding $PROJECT_ID \
    --member serviceAccount:riskpipe-runner@$PROJECT_ID.iam.gserviceaccount.com --role $role
done

bq mk --dataset $PROJECT_ID:riskpipe
gcloud artifacts repositories create riskpipe --repository-format docker --location $REGION
```

## Build, deploy, schedule
```bash
IMAGE=$REGION-docker.pkg.dev/$PROJECT_ID/riskpipe/riskpipe:latest
gcloud auth configure-docker $REGION-docker.pkg.dev
docker build -f deploy/Dockerfile -t $IMAGE . && docker push $IMAGE
sed -e "s/PROJECT_ID/$PROJECT_ID/g" -e "s/REGION/$REGION/g" deploy/cloudrun-job.yaml > /tmp/job.yaml
gcloud run jobs replace /tmp/job.yaml --region $REGION
gcloud run jobs execute riskpipe-daily --region $REGION --wait      # manual test run

gcloud scheduler jobs create http riskpipe-weekdays --location $REGION \
  --schedule "0 18 * * 1-5" --time-zone "America/New_York" \
  --uri "https://$REGION-run.googleapis.com/apis/run.googleapis.com/v1/namespaces/$PROJECT_ID/jobs/riskpipe-daily:run" \
  --http-method POST --oauth-service-account-email riskpipe-runner@$PROJECT_ID.iam.gserviceaccount.com
```

## Running the GenAI layer against Vertex AI locally
```bash
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT=$PROJECT_ID
riskpipe --provider vertex brief
riskpipe --provider vertex eval        # same golden set and thresholds as the offline mock
```

## Design notes
- **No secrets in the image.** On Cloud Run the job authenticates to Vertex AI and BigQuery as its
  service account (ADC). Locally, the Gemini Developer API key lives in `.env`, which is git-ignored.
- **The job is idempotent.** Analytical tables are fully rebuilt and BigQuery loads use `WRITE_TRUNCATE`,
  so a retried run can't duplicate data.
- **Failure handling.** A failed run is recorded in `pipeline_runs` with its error, and Cloud Run
  retries once (`maxRetries: 1`). If the LLM output fails validation, the deterministic template
  briefing is published instead.
