from prefect import flow, task
import subprocess

@task
def run_training():
    subprocess.run(["python", "train.py"], check=True)

@flow
def ml_pipeline():
    run_training()

if __name__ == "__main__":
    ml_pipeline()

