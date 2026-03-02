FROM python:3.12-slim

# Install OpenGL libraries required by OpenCV (fixes libGL.so.1 error)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
EXPOSE 8080

# Railway sets PORT at runtime - use Python to read env (avoids shell expansion issues)
CMD ["python", "start.py"]
