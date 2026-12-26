FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY sua_gemini_server.py .

ENV PORT=7860
EXPOSE 7860

CMD ["python", "sua_gemini_server.py"]
