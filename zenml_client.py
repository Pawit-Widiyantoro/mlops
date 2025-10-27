from zenml.client import Client

client = Client()
runs = client.list_pipeline_runs()

for run in runs:
    print(f"Run: {run.name} | ID: {run.id} | Status: {run.status} {run.metadata} {run.model_config}")
