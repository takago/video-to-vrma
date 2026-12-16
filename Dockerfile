FROM node:22-slim AS viewer
WORKDIR /build/web
COPY web/ .
RUN npm install --no-audit --no-fund && npm run build

FROM python:3.12-slim
ARG INSTANTHMR_REF=main
RUN apt-get update && apt-get install -y --no-install-recommends git ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu128
RUN git clone https://github.com/Naturalpad-studio/InstantHMR.git /opt/InstantHMR && git -C /opt/InstantHMR checkout "$INSTANTHMR_REF" && pip install --no-cache-dir -r /opt/InstantHMR/requirements.txt
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir fastapi">=0.115,<1" uvicorn"[standard]>=0.34,<1" scipy">=1.13,<2" pillow">=10,<13"
COPY video_to_vrma video_to_vrma
COPY tools/fetch-milo.py tools/fetch-milo.py
ARG MILO_REF=main
RUN python tools/fetch-milo.py --ref "$MILO_REF"
COPY --from=viewer /build/video_to_vrma/viewer.js /app/video_to_vrma/viewer.js
ENV PYTHONPATH=/opt/InstantHMR:/app HF_HOME=/cache/huggingface TORCH_HOME=/cache/torch PYTHONUNBUFFERED=1
EXPOSE 28004
CMD ["python","-m","uvicorn","video_to_vrma.server:app","--host","0.0.0.0","--port","28004","--workers","1","--ws","websockets","--ws-max-size","2097152","--ws-max-queue","2"]
