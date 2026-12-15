FROM python:3.11-slim
WORKDIR /app
COPY requirements-web.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV OPINIONIA_WEB=1 PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["streamlit", "run", "web_app.py", "--server.address=0.0.0.0", "--server.port=7860", "--server.headless=true"]
