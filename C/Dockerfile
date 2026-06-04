FROM cr.yandex/crp2q2b12lka2f8enigt/pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir \
    "vllm==0.11.0" \
    "transformers==4.56.1"

WORKDIR /workspace
COPY . .

ENTRYPOINT ["python3", "solution.py"]
ENV MAX_MODEL_LEN=2048
ENV MAX_NEW_TOKENS=400
ENV GPU_MEMORY_UTILIZATION=0.9
