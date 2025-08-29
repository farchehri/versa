FROM python:3.10-bullseye

# Disable post-invoke cleanup that fails
RUN echo 'DPkg::Post-Invoke {"";}; APT::Update::Post-Invoke {"";};' > /etc/apt/apt.conf.d/99no-post-invoke

# Install dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    libatlas-base-dev \
    && rm -rf /var/lib/apt/lists/* /var/cache/apt/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
#COPY data/ data/

EXPOSE 8080
CMD exec gunicorn -b 0.0.0.0:$PORT app:app

